#!/usr/bin/env python3
"""Prepare and verify reproducible qualitative visualization data for PromptDA vs SACGv2.

This script inspects an existing comparison run (default: ScanNet++ seed 42),
verifies aggregate metrics against per-frame evaluation records, deterministically
selects representative frames across the per-frame MAE improvement distribution
(strongly improved, moderately improved, near-median, and degraded), reuses
existing verified predictions when available or runs inference with the exact
evaluation pipeline and checkpoints, saves float32 NPY arrays (metres) plus
RGB PNGs and provenance manifests, and verifies saved artifacts against the
reported quantitative evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compare_inference import assert_prediction_size, build_transforms, move_batch_to_device  # noqa: E402
from dataset import dataset_keys as keys  # noqa: E402
from dataset.dataset import collate_fn  # noqa: E402
from dataset.experiment import save_manifest  # noqa: E402
from dataset.sacg_data import build_dataset  # noqa: E402
from promptda.promptda import PromptDA  # noqa: E402
from promptda.sacg_v2 import PromptDASACGv2  # noqa: E402
from training.metrics import aggregate_metrics, compute_depth_metrics_per_image  # noqa: E402

DEFAULT_COMPARE_DIR = REPO_ROOT / "results" / "sacgv2_scannetpp_fair_v1_seed_42_compare"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent

V2_CONFIG_KEYS = {
    "width": "v2_width",
    "norm": "v2_norm",
    "use_features": "v2_features",
    "feature_projection": "v2_projection",
    "use_residual": "v2_residual_input",
    "raw_sparse": "v2_raw_sparse",
    "multiscale": "v2_multiscale",
    "gated": "v2_gated",
    "correction": "v2_correction",
    "correction_bound": "v2_correction_bound",
    "residual_clip": "v2_residual_clip",
    "max_depth": "v2_max_depth",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare_dir",
        type=Path,
        default=DEFAULT_COMPARE_DIR,
        help="Comparison results directory with comparison_results.json, eval_manifest.json, per_frame_metrics.json.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for qualitative_data (default: script directory).",
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Optional override for dataset root if moved from recorded config.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device. 'auto' uses CUDA only if >= 5 GiB free VRAM is available, else CPU.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute difference between recomputed and recorded per-frame metrics.",
    )
    parser.add_argument(
        "--force_infer",
        action="store_true",
        help="Re-run model inference even if saved predictions already exist under output_dir or compare_dir.",
    )
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Only verify already-saved qualitative artifacts against recorded evaluation metrics.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_repo_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def resolve_promptda_ckpt(baseline_ckpt: str | None, encoder: str) -> tuple[str, Path | None]:
    if baseline_ckpt:
        local = resolve_repo_path(baseline_ckpt)
        if local is not None and local.exists():
            return str(local), local
        repo_id = baseline_ckpt
    else:
        repo_id = PromptDA.HF_REPOS[encoder]

    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename="model.ckpt",
            local_files_only=True,
        )
        return repo_id, Path(cached)
    except Exception:
        return repo_id, None


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes >= 5 * 1024**3:
            return torch.device("cuda")
    return torch.device("cpu")


def compute_distribution_summary(per_frame: list[dict], method_name: str) -> dict:
    base_l1 = np.array([row["baseline"]["L1"] for row in per_frame], dtype=np.float64)
    cand_l1 = np.array([row[method_name]["L1"] for row in per_frame], dtype=np.float64)
    imp = base_l1 - cand_l1
    rel_pct = (imp / np.maximum(base_l1, 1e-12)) * 100.0
    percentiles = [0, 0.5, 1, 2, 5, 10, 25, 50, 75, 90, 95, 98, 99, 99.5, 100]
    return {
        "frame_count": len(per_frame),
        "scene_count": len({row["identifier"].split("/")[0] for row in per_frame}),
        "baseline_mae_m": {
            "mean": float(base_l1.mean()),
            "median": float(np.median(base_l1)),
            "std": float(base_l1.std()),
            "min": float(base_l1.min()),
            "max": float(base_l1.max()),
        },
        f"{method_name}_mae_m": {
            "mean": float(cand_l1.mean()),
            "median": float(np.median(cand_l1)),
            "std": float(cand_l1.std()),
            "min": float(cand_l1.min()),
            "max": float(cand_l1.max()),
        },
        "mae_improvement_m": {
            "definition": "baseline_L1 - sacgv2_L1 (positive means SACGv2 has lower MAE)",
            "mean": float(imp.mean()),
            "median": float(np.median(imp)),
            "std": float(imp.std()),
            "improved_count": int((imp > 0).sum()),
            "degraded_count": int((imp < 0).sum()),
            "equal_count": int((imp == 0).sum()),
            "improved_fraction": float((imp > 0).mean()),
            "percentiles": {f"p{p}": float(np.percentile(imp, p)) for p in percentiles},
        },
        "mae_relative_improvement_pct": {
            "mean": float(rel_pct.mean()),
            "median": float(np.median(rel_pct)),
            "percentiles": {f"p{p}": float(np.percentile(rel_pct, p)) for p in percentiles},
        },
    }


def select_representative_samples(per_frame: list[dict], method_name: str) -> list[dict]:
    """Deterministically select 12 representative samples across 4 improvement regimes.

    Regimes (3 distinct scenes each where available):
      1. strongly_improved: top 3 distinct-scene frames by MAE improvement (m).
      2. moderately_improved: 3 distinct-scene frames nearest to percentiles
         96.7%, 96.0%, and 94.5% of the MAE improvement distribution.
      3. near_median: 3 distinct-scene frames closest to the 50th percentile.
      4. degraded: bottom 3 distinct-scene frames by MAE improvement (most negative).
    """
    n = len(per_frame)
    records = []
    for idx, row in enumerate(per_frame):
        base_l1 = float(row["baseline"]["L1"])
        cand_l1 = float(row[method_name]["L1"])
        records.append({
            "dataset_index": idx,
            "identifier": row["identifier"],
            "scene": row["identifier"].split("/")[0],
            "baseline_mae_m": base_l1,
            "sacgv2_mae_m": cand_l1,
            "mae_improvement_m": base_l1 - cand_l1,
            "mae_relative_improvement_pct": ((base_l1 - cand_l1) / base_l1) * 100.0 if base_l1 > 0 else float("nan"),
        })

    # Ascending order by MAE improvement, tie-broken deterministically by identifier
    sorted_asc = sorted(records, key=lambda r: (r["mae_improvement_m"], r["identifier"]))
    for rank_asc, rec in enumerate(sorted_asc):
        rec["rank_ascending"] = rank_asc + 1
        rec["rank_descending"] = n - rank_asc
        rec["improvement_percentile"] = (rank_asc / max(n - 1, 1)) * 100.0

    used_scenes: set[str] = set()
    used_ids: set[str] = set()
    selected: list[dict] = []

    def take_distinct(candidates: list[dict], count: int, category: str, note: str):
        picked = 0
        for rec in candidates:
            if rec["identifier"] in used_ids or rec["scene"] in used_scenes:
                continue
            item = dict(rec)
            item["category"] = category
            item["selection_rule"] = note
            selected.append(item)
            used_ids.add(rec["identifier"])
            used_scenes.add(rec["scene"])
            picked += 1
            if picked == count:
                return
        for rec in candidates:
            if rec["identifier"] in used_ids:
                continue
            item = dict(rec)
            item["category"] = category
            item["selection_rule"] = note + " (fallback shared scene)"
            selected.append(item)
            used_ids.add(rec["identifier"])
            picked += 1
            if picked == count:
                return

    # 1. Strongly improved (top of distribution)
    take_distinct(
        list(reversed(sorted_asc)),
        3,
        "strongly_improved",
        "Top distinct-scene frames by MAE improvement (baseline_L1 - sacgv2_L1)",
    )

    # 2. Moderately improved (upper-middle tail, p96.7 / p96.0 / p94.5)
    for target_p in (96.7, 96.0, 94.5):
        target_pos = int(round((target_p / 100.0) * (n - 1)))
        by_dist = sorted(
            [r for r in sorted_asc if r["mae_improvement_m"] > 0],
            key=lambda r: (abs((r["rank_ascending"] - 1) - target_pos), r["identifier"]),
        )
        take_distinct(
            by_dist,
            1,
            "moderately_improved",
            f"Distinct-scene frame closest to p{target_p:.1f} of MAE improvement distribution",
        )

    # 3. Near-median (closest to 50th percentile)
    median_pos = (n - 1) / 2.0
    near_median_candidates = sorted(
        sorted_asc,
        key=lambda r: (abs((r["rank_ascending"] - 1) - median_pos), r["identifier"]),
    )
    take_distinct(
        near_median_candidates,
        3,
        "near_median",
        "Distinct-scene frames closest to median (p50.0) MAE improvement",
    )

    # 4. Degraded (negative tail)
    degraded_candidates = [r for r in sorted_asc if r["mae_improvement_m"] < 0]
    take_distinct(
        degraded_candidates,
        3,
        "degraded",
        "Most degraded distinct-scene frames (negative MAE improvement)",
    )

    return selected


def sample_folder_name(idx_1based: int, category: str, identifier: str) -> str:
    safe_id = identifier.replace("/", "_")
    return f"{idx_1based:02d}_{category}__{safe_id}"


def try_load_existing_compare_predictions(compare_dir: Path, identifier: str) -> tuple[np.ndarray, np.ndarray] | None:
    pred_root = compare_dir / "predictions" / identifier
    base_path = Path(str(pred_root) + "_baseline.npy")
    sacg_path = Path(str(pred_root) + "_sacg.npy")
    if base_path.is_file() and sacg_path.is_file():
        return np.load(base_path).astype(np.float32), np.load(sacg_path).astype(np.float32)
    return None


def try_load_existing_sample_arrays(sample_dir: Path) -> dict[str, np.ndarray] | None:
    required = [
        "rgb.png",
        "sparse_lidar_depth.npy",
        "gt_depth.npy",
        "promptda_depth.npy",
        "sacgv2_depth.npy",
        "valid_mask.npy",
    ]
    if not all((sample_dir / name).is_file() for name in required):
        return None
    bgr = cv2.imread(str(sample_dir / "rgb.png"), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return {
        "rgb_u8": rgb_u8,
        "sparse_lidar_depth": np.load(sample_dir / "sparse_lidar_depth.npy"),
        "gt_depth": np.load(sample_dir / "gt_depth.npy"),
        "promptda_depth": np.load(sample_dir / "promptda_depth.npy"),
        "sacgv2_depth": np.load(sample_dir / "sacgv2_depth.npy"),
        "valid_mask": np.load(sample_dir / "valid_mask.npy"),
    }


def evaluate_arrays(
    rgb_u8: np.ndarray,
    gt_depth: np.ndarray,
    promptda_depth: np.ndarray,
    sacgv2_depth: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[dict, dict]:
    rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_u8.transpose(2, 0, 1), dtype=np.float32) / 255.0).unsqueeze(0)
    gt_t = torch.from_numpy(gt_depth.astype(np.float32))[None, None]
    base_t = torch.from_numpy(promptda_depth.astype(np.float32))[None, None]
    v2_t = torch.from_numpy(sacgv2_depth.astype(np.float32))[None, None]
    mask_t = torch.from_numpy(valid_mask.astype(bool))[None, None]

    base_metrics = compute_depth_metrics_per_image(base_t, gt_t, rgb=rgb_t, valid_mask=mask_t)[0]
    v2_metrics = compute_depth_metrics_per_image(v2_t, gt_t, rgb=rgb_t, valid_mask=mask_t)[0]
    return base_metrics, v2_metrics


def verify_against_recorded(
    computed_base: dict,
    computed_v2: dict,
    recorded_row: dict,
    method_name: str,
    tolerance: float,
) -> dict:
    rec_base = recorded_row["baseline"]
    rec_v2 = recorded_row[method_name]
    base_diffs = {k: abs(float(computed_base[k]) - float(rec_base[k])) for k in rec_base}
    v2_diffs = {k: abs(float(computed_v2[k]) - float(rec_v2[k])) for k in rec_v2}
    max_base_diff = max(base_diffs.values())
    max_v2_diff = max(v2_diffs.values())
    max_diff = max(max_base_diff, max_v2_diff)
    if max_diff > tolerance:
        raise ValueError(
            f"Metric verification failed for {recorded_row['identifier']}: "
            f"max diff {max_diff:.6e} > tolerance {tolerance:.6e}"
        )
    return {
        "verified": True,
        "tolerance": tolerance,
        "max_abs_diff_baseline": max_base_diff,
        "max_abs_diff_sacgv2": max_v2_diff,
        "max_abs_diff_all_metrics": max_diff,
        "l1_abs_diff_baseline": base_diffs["L1"],
        "l1_abs_diff_sacgv2": v2_diffs["L1"],
    }


def load_models(cfg: dict, sacg_ckpt_path: Path, promptda_arg: str | None, device: torch.device):
    config_path = sacg_ckpt_path.parent / "run_config.json"
    with config_path.open() as f:
        run_cfg = json.load(f)
    if run_cfg.get("refiner") != "sacgv2":
        raise ValueError(f"Not a SACGv2 checkpoint config: {config_path}")

    baseline = PromptDA.from_pretrained(
        pretrained_model_name_or_path=promptda_arg,
        encoder=cfg["encoder"],
        use_mlf=False,
        dpt_variant=cfg["dpt_variant"],
    ).to(device).eval()

    sacg_model = PromptDASACGv2.from_pretrained(
        encoder=cfg["encoder"],
        promptda_ckpt=promptda_arg,
        dpt_variant=cfg["dpt_variant"],
        **{name: run_cfg[k] for name, k in V2_CONFIG_KEYS.items()},
    )
    sacg_model.load_sacg_checkpoint(str(sacg_ckpt_path))
    sacg_model = sacg_model.to(device).eval()

    if device.type == "cpu":
        from dinov2.layers import attention

        attention.XFORMERS_AVAILABLE = False

    return baseline, sacg_model, run_cfg


def main():
    args = parse_args()
    compare_dir = args.compare_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    comp_path = compare_dir / "comparison_results.json"
    eval_manifest_path = compare_dir / "eval_manifest.json"
    per_frame_path = compare_dir / "per_frame_metrics.json"
    for req in (comp_path, eval_manifest_path, per_frame_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required evaluation artifact: {req}")

    comp_results = json.loads(comp_path.read_text())
    eval_manifest = json.loads(eval_manifest_path.read_text())
    per_frame = json.loads(per_frame_path.read_text())

    cfg = dict(comp_results["protocol"]["config"])
    if args.data_root is not None:
        cfg["data_root"] = str(args.data_root)
    method_name = cfg.get("refiner", "sacgv2")

    # 1. Verify aggregate consistency between per_frame_metrics.json and comparison_results.json
    reagg_base = aggregate_metrics([r["baseline"] for r in per_frame])
    reagg_v2 = aggregate_metrics([r[method_name] for r in per_frame])
    agg_base_diff = max(abs(reagg_base[k] - comp_results["baseline"][k]) for k in comp_results["baseline"])
    agg_v2_diff = max(abs(reagg_v2[k] - comp_results[method_name][k]) for k in comp_results[method_name])
    if max(agg_base_diff, agg_v2_diff) > 1e-10:
        raise ValueError(
            f"Aggregate mismatch between per_frame_metrics.json and comparison_results.json: "
            f"{max(agg_base_diff, agg_v2_diff):.3e}"
        )

    # 2. Verify eval_manifest ordering matches per_frame_metrics ordering
    if len(per_frame) != eval_manifest["frame_count"]:
        raise ValueError("Frame count mismatch between per_frame_metrics.json and eval_manifest.json")
    for idx, (row, ident) in enumerate(zip(per_frame, eval_manifest["identifiers"])):
        if row["identifier"] != ident:
            raise ValueError(f"Identifier mismatch at index {idx}: {row['identifier']} != {ident}")

    # 3. Distribution summary and deterministic representative selection
    dist_summary = compute_distribution_summary(per_frame, method_name)
    dist_path = output_dir / "distribution_summary.json"
    dist_path.write_text(json.dumps(dist_summary, indent=2) + "\n")

    selected = select_representative_samples(per_frame, method_name)

    # 4. Resolve provenance (PromptDA + SACGv2 checkpoints)
    sacg_ckpt_path = resolve_repo_path(cfg["sacg_ckpt"])
    if sacg_ckpt_path is None or not sacg_ckpt_path.is_file():
        raise FileNotFoundError(f"SACGv2 checkpoint missing: {cfg['sacg_ckpt']}")
    run_config_path = sacg_ckpt_path.parent / "run_config.json"
    run_cfg = json.loads(run_config_path.read_text())
    ckpt_meta = torch.load(sacg_ckpt_path, map_location="cpu", weights_only=False)
    promptda_repo_or_path, promptda_local_path = resolve_promptda_ckpt(cfg.get("baseline_ckpt"), cfg["encoder"])

    provenance = {
        "compare_dir": str(compare_dir.relative_to(REPO_ROOT)),
        "comparison_results_sha256": sha256_file(comp_path),
        "eval_manifest_sha256": eval_manifest["sha256"],
        "per_frame_metrics_sha256": sha256_file(per_frame_path),
        "dataset": cfg["dataset"],
        "split": cfg["split"],
        "data_root": cfg["data_root"],
        "data_seed": cfg["data_seed"],
        "model_seed": cfg["seed"],
        "max_samples": cfg["max_samples"],
        "resolution_hw": [cfg["image_height"], cfg["image_width"]],
        "depth_scale": cfg["depth_scale"],
        "use_rgb_masks": not cfg.get("ignore_rgb_masks", False),
        "depth_units": "metres",
        "minimum_gt_depth_m": 0.01,
        "promptda_checkpoint": {
            "source": promptda_repo_or_path,
            "local_cache_path": str(promptda_local_path) if promptda_local_path else None,
            "sha256": sha256_file(promptda_local_path) if promptda_local_path else None,
            "encoder": cfg["encoder"],
            "dpt_variant": cfg["dpt_variant"],
        },
        "sacgv2_checkpoint": {
            "path": str(sacg_ckpt_path.relative_to(REPO_ROOT)),
            "sha256": sha256_file(sacg_ckpt_path),
            "run_config_path": str(run_config_path.relative_to(REPO_ROOT)),
            "step": int(ckpt_meta.get("step", -1)),
            "best_l1": float(ckpt_meta.get("best_l1", float("nan"))),
            "architecture": {k: run_cfg[v] for k, v in V2_CONFIG_KEYS.items()},
        },
    }

    # Lazy-load dataset and models only if needed
    dataset = None
    models = None
    device = choose_device(args.device)

    samples_root = output_dir / "samples"
    samples_root.mkdir(parents=True, exist_ok=True)
    manifest_samples = []

    for order_idx, sel in enumerate(selected, start=1):
        idx = sel["dataset_index"]
        identifier = sel["identifier"]
        recorded_row = per_frame[idx]
        folder_name = sample_folder_name(order_idx, sel["category"], identifier)
        sample_dir = samples_root / folder_name
        sample_dir.mkdir(parents=True, exist_ok=True)

        source_mode = None
        baseline_vs_coarse_max_diff = None

        # A) Try reusing already-saved qualitative_data arrays if present and verified
        if not args.force_infer:
            existing = try_load_existing_sample_arrays(sample_dir)
            if existing is not None:
                try:
                    comp_b, comp_v2 = evaluate_arrays(
                        existing["rgb_u8"],
                        existing["gt_depth"],
                        existing["promptda_depth"],
                        existing["sacgv2_depth"],
                        existing["valid_mask"],
                    )
                    ver = verify_against_recorded(comp_b, comp_v2, recorded_row, method_name, args.tolerance)
                    arrays = existing
                    source_mode = "reused_verified_qualitative_arrays"
                except Exception:
                    existing = None
            else:
                existing = None
        else:
            existing = None

        if args.verify_only:
            if existing is None:
                raise RuntimeError(f"--verify_only failed: missing or invalid saved arrays in {sample_dir}")
        elif existing is None:
            # Need dataset sample (RGB, sparse LiDAR, GT, valid mask)
            if dataset is None:
                dataset = build_dataset(
                    SimpleNamespace(**cfg),
                    split=cfg["split"],
                    max_samples=cfg["max_samples"],
                    transform=build_transforms("val"),
                )
                # Verify dataset manifest matches eval_manifest
                if len(dataset) != eval_manifest["frame_count"]:
                    raise RuntimeError("Rebuilt dataset length does not match eval_manifest.json")
                tmp_manifest = [s[0] if not hasattr(dataset, "dataset_folder") else f"{s[0]}/{s[1]}" for s in dataset.samples]
                if tmp_manifest != eval_manifest["identifiers"]:
                    raise RuntimeError("Rebuilt dataset identifiers do not match eval_manifest.json")

            sample = dataset[idx]
            batch = move_batch_to_device(collate_fn([sample]), device)
            rgb_t = batch[keys.COLOR_IMG]
            gt_t = batch[keys.HIGH_RES_DEPTH_IMG]
            sparse_t = batch[keys.LOW_RES_DEPTH_IMG]
            valid_t = batch.get(keys.VALID_MASK_IMG)
            valid_bool_t = ((gt_t > 0.01) & torch.isfinite(gt_t)) if valid_t is None else (
                valid_t.bool() & (gt_t > 0.01) & torch.isfinite(gt_t)
            )

            rgb_u8 = np.clip(rgb_t[0].cpu().numpy().transpose(1, 2, 0) * 255.0, 0.0, 255.0).round().astype(np.uint8)
            sparse_np = sparse_t[0, 0].cpu().numpy().astype(np.float32)
            gt_np = gt_t[0, 0].cpu().numpy().astype(np.float32)
            valid_np = valid_bool_t[0, 0].cpu().numpy().astype(bool)

            # B) Try reusing compare_dir/predictions/*.npy if present and verified
            reused_preds = None if args.force_infer else try_load_existing_compare_predictions(compare_dir, identifier)
            if reused_preds is not None:
                pred_base_np, pred_v2_np = reused_preds
                comp_b, comp_v2 = evaluate_arrays(rgb_u8, gt_np, pred_base_np, pred_v2_np, valid_np)
                ver = verify_against_recorded(comp_b, comp_v2, recorded_row, method_name, args.tolerance)
                source_mode = "reused_verified_compare_predictions"
            else:
                # C) Run exact inference using original PromptDA + SACGv2 checkpoints
                if models is None:
                    print(f"Loading PromptDA and SACGv2 models on {device}...", flush=True)
                    models = load_models(cfg, sacg_ckpt_path, cfg.get("baseline_ckpt"), device)
                baseline_model, sacg_model, _ = models
                with torch.no_grad():
                    baseline_depth = baseline_model(rgb_t, sparse_t)
                    sacg_output = sacg_model(rgb_t, sparse_t)
                torch.testing.assert_close(
                    baseline_depth,
                    sacg_output["coarse_depth"],
                    msg="Baseline and SACGv2 coarse predictions differ",
                )
                baseline_vs_coarse_max_diff = float((baseline_depth - sacg_output["coarse_depth"]).abs().max().item())
                assert_prediction_size(baseline_depth, gt_t.shape[-2:], "baseline_depth")
                assert_prediction_size(sacg_output["refined_depth"], gt_t.shape[-2:], "refined_depth")

                pred_base_np = baseline_depth[0, 0].cpu().numpy().astype(np.float32)
                pred_v2_np = sacg_output["refined_depth"][0, 0].cpu().numpy().astype(np.float32)

                # Save arrays first, then reload/evaluate from disk-compatible float32/uint8 representations
                arrays = {
                    "rgb_u8": rgb_u8,
                    "sparse_lidar_depth": sparse_np,
                    "gt_depth": gt_np,
                    "promptda_depth": pred_base_np,
                    "sacgv2_depth": pred_v2_np,
                    "valid_mask": valid_np,
                }
                comp_b, comp_v2 = evaluate_arrays(rgb_u8, gt_np, pred_base_np, pred_v2_np, valid_np)
                ver = verify_against_recorded(comp_b, comp_v2, recorded_row, method_name, args.tolerance)
                source_mode = f"checkpoint_inference_{device.type}"

            if reused_preds is not None:
                arrays = {
                    "rgb_u8": rgb_u8,
                    "sparse_lidar_depth": sparse_np,
                    "gt_depth": gt_np,
                    "promptda_depth": pred_base_np,
                    "sacgv2_depth": pred_v2_np,
                    "valid_mask": valid_np,
                }

            # Persist sample artifacts
            cv2.imwrite(str(sample_dir / "rgb.png"), cv2.cvtColor(arrays["rgb_u8"], cv2.COLOR_RGB2BGR))
            np.save(sample_dir / "sparse_lidar_depth.npy", arrays["sparse_lidar_depth"].astype(np.float32))
            np.save(sample_dir / "gt_depth.npy", arrays["gt_depth"].astype(np.float32))
            np.save(sample_dir / "promptda_depth.npy", arrays["promptda_depth"].astype(np.float32))
            np.save(sample_dir / "sacgv2_depth.npy", arrays["sacgv2_depth"].astype(np.float32))
            np.save(sample_dir / "valid_mask.npy", arrays["valid_mask"].astype(bool))

        # Reload from disk and verify shapes, dtypes, finiteness, and metrics
        disk_arrays = try_load_existing_sample_arrays(sample_dir)
        assert disk_arrays is not None
        assert disk_arrays["sparse_lidar_depth"].dtype == np.float32
        assert disk_arrays["gt_depth"].dtype == np.float32
        assert disk_arrays["promptda_depth"].dtype == np.float32
        assert disk_arrays["sacgv2_depth"].dtype == np.float32
        assert disk_arrays["valid_mask"].dtype == np.bool_
        vm = disk_arrays["valid_mask"]
        assert vm.any(), f"No valid GT pixels for {identifier}"
        assert np.isfinite(disk_arrays["promptda_depth"][vm]).all()
        assert np.isfinite(disk_arrays["sacgv2_depth"][vm]).all()

        disk_b, disk_v2 = evaluate_arrays(
            disk_arrays["rgb_u8"],
            disk_arrays["gt_depth"],
            disk_arrays["promptda_depth"],
            disk_arrays["sacgv2_depth"],
            disk_arrays["valid_mask"],
        )
        ver = verify_against_recorded(disk_b, disk_v2, recorded_row, method_name, args.tolerance)

        computed_base_mae = float(disk_b["L1"])
        computed_v2_mae = float(disk_v2["L1"])
        computed_imp = computed_base_mae - computed_v2_mae
        recorded_base_mae = float(recorded_row["baseline"]["L1"])
        recorded_v2_mae = float(recorded_row[method_name]["L1"])
        recorded_imp = recorded_base_mae - recorded_v2_mae

        rel_dir = f"samples/{folder_name}"
        file_records = {}
        for fname in [
            "rgb.png",
            "sparse_lidar_depth.npy",
            "gt_depth.npy",
            "promptda_depth.npy",
            "sacgv2_depth.npy",
            "valid_mask.npy",
        ]:
            fpath = sample_dir / fname
            file_records[fname] = {
                "path": f"{rel_dir}/{fname}",
                "sha256": sha256_file(fpath),
            }

        sample_meta = {
            "sample_id": identifier,
            "scene_id": sel["scene"],
            "category": sel["category"],
            "selection_rule": sel["selection_rule"],
            "dataset_index": idx,
            "improvement_rank_ascending": sel["rank_ascending"],
            "improvement_rank_descending": sel["rank_descending"],
            "improvement_percentile": sel["improvement_percentile"],
            "source_mode": source_mode,
            "baseline_vs_coarse_max_diff": baseline_vs_coarse_max_diff,
            "shapes": {
                "rgb_png": list(disk_arrays["rgb_u8"].shape),
                "sparse_lidar_depth": list(disk_arrays["sparse_lidar_depth"].shape),
                "gt_depth": list(disk_arrays["gt_depth"].shape),
                "promptda_depth": list(disk_arrays["promptda_depth"].shape),
                "sacgv2_depth": list(disk_arrays["sacgv2_depth"].shape),
                "valid_mask": list(disk_arrays["valid_mask"].shape),
            },
            "valid_pixels": {
                "count": int(vm.sum()),
                "total": int(vm.size),
                "fraction": float(vm.mean()),
                "gt_min_m": float(disk_arrays["gt_depth"][vm].min()),
                "gt_max_m": float(disk_arrays["gt_depth"][vm].max()),
            },
            "metrics": {
                "recorded": {
                    "promptda_mae_m": recorded_base_mae,
                    "sacgv2_mae_m": recorded_v2_mae,
                    "mae_improvement_m": recorded_imp,
                    "mae_improvement_cm": recorded_imp * 100.0,
                    "mae_relative_improvement_pct": (recorded_imp / recorded_base_mae) * 100.0,
                    "promptda": recorded_row["baseline"],
                    "sacgv2": recorded_row[method_name],
                },
                "computed": {
                    "promptda_mae_m": computed_base_mae,
                    "sacgv2_mae_m": computed_v2_mae,
                    "mae_improvement_m": computed_imp,
                    "mae_improvement_cm": computed_imp * 100.0,
                    "mae_relative_improvement_pct": (computed_imp / computed_base_mae) * 100.0,
                    "promptda": disk_b,
                    "sacgv2": disk_v2,
                },
                "verification": ver,
            },
            "provenance": {
                "promptda_checkpoint": provenance["promptda_checkpoint"],
                "sacgv2_checkpoint": provenance["sacgv2_checkpoint"],
                "eval_manifest_sha256": provenance["eval_manifest_sha256"],
                "dataset": provenance["dataset"],
                "split": provenance["split"],
                "data_seed": provenance["data_seed"],
                "model_seed": provenance["model_seed"],
            },
            "files": file_records,
        }
        (sample_dir / "metadata.json").write_text(json.dumps(sample_meta, indent=2) + "\n")
        manifest_samples.append(sample_meta)
        print(
            f"[{order_idx:02d}/{len(selected)}] {sel['category']:19s} | {identifier:24s} | "
            f"PromptDA={computed_base_mae*100:5.2f}cm | SACGv2={computed_v2_mae*100:5.2f}cm | "
            f"Imp={computed_imp*100:+6.2f}cm | diff={ver['max_abs_diff_all_metrics']:.2e} | {source_mode}",
            flush=True,
        )

    # 5. Write samples_summary.csv and top-level manifest.json
    csv_path = output_dir / "samples_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "order",
                "category",
                "sample_id",
                "dataset_index",
                "improvement_percentile",
                "promptda_mae_m",
                "sacgv2_mae_m",
                "mae_improvement_m",
                "mae_improvement_cm",
                "mae_relative_improvement_pct",
                "valid_fraction",
                "max_metric_diff",
                "sample_dir",
            ],
        )
        writer.writeheader()
        for idx_1, sm in enumerate(manifest_samples, start=1):
            m = sm["metrics"]["computed"]
            writer.writerow({
                "order": idx_1,
                "category": sm["category"],
                "sample_id": sm["sample_id"],
                "dataset_index": sm["dataset_index"],
                "improvement_percentile": f"{sm['improvement_percentile']:.2f}",
                "promptda_mae_m": f"{m['promptda_mae_m']:.6f}",
                "sacgv2_mae_m": f"{m['sacgv2_mae_m']:.6f}",
                "mae_improvement_m": f"{m['mae_improvement_m']:.6f}",
                "mae_improvement_cm": f"{m['mae_improvement_cm']:.4f}",
                "mae_relative_improvement_pct": f"{m['mae_relative_improvement_pct']:.2f}",
                "valid_fraction": f"{sm['valid_pixels']['fraction']:.4f}",
                "max_metric_diff": f"{sm['metrics']['verification']['max_abs_diff_all_metrics']:.2e}",
                "sample_dir": f"samples/{sample_folder_name(idx_1, sm['category'], sm['sample_id'])}",
            })

    manifest = {
        "schema_version": "1.0",
        "description": "Reproducible qualitative visualization dataset for PromptDA vs SACGv2.",
        "notes": [
            "All depth arrays (sparse_lidar_depth.npy, gt_depth.npy, promptda_depth.npy, sacgv2_depth.npy) are float32 in metres.",
            "valid_mask.npy is a boolean array matching training/metrics.py validity (valid_mask & (gt > 0.01) & isfinite(gt)).",
            "rgb.png stores the preprocessed (756x1008) RGB input image; dividing uint8 values by 255.0 recovers the exact float32 tensor.",
            "At the time of preparation, ScanNet++ (seeds 10, 26, 42) had completed SACGv2 checkpoints and quantitative evaluations; seed 42 was selected as the canonical single-checkpoint evaluation set.",
        ],
        "script": "paper/figures/qualitative_data/prepare_qualitative_data.py",
        "provenance": provenance,
        "aggregate_verification": {
            "reported_baseline_L1_m": comp_results["baseline"]["L1"],
            "reported_sacgv2_L1_m": comp_results[method_name]["L1"],
            "reported_l1_improvement_pct": comp_results["improvements_percent"]["L1"],
            "per_frame_aggregate_max_diff": float(max(agg_base_diff, agg_v2_diff)),
            "selected_samples_max_metric_diff": max(
                sm["metrics"]["verification"]["max_abs_diff_all_metrics"] for sm in manifest_samples
            ),
            "all_samples_verified": all(sm["metrics"]["verification"]["verified"] for sm in manifest_samples),
        },
        "distribution_summary": dist_summary,
        "selected_samples_count": len(manifest_samples),
        "samples": manifest_samples,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved qualitative dataset ({len(manifest_samples)} samples) -> {output_dir}")


if __name__ == "__main__":
    main()
