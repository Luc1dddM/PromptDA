"""Rank saved PromptDA/SACG evaluations and render the selected frames."""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
DEFAULT_RUNS = [
    ROOT / "results/arkit_sacg_all_fair_v1_seed_42_learnable",
    ROOT / "results/scannetpp_20k_fair_v1_seed_42_learnable",
]


def rank_frames(metrics_path, rank_by, top_k):
    frames = []
    for row in json.loads(metrics_path.read_text()):
        baseline = row["baseline"]["L1"] * 100
        sacg = row["sacg"]["L1"] * 100
        if math.isfinite(baseline) and math.isfinite(sacg):
            frames.append({
                "identifier": row["identifier"],
                "baseline_mae_cm": baseline,
                "sacg_mae_cm": sacg,
                "improvement_cm": baseline - sacg,
            })
    key = {"baseline": "baseline_mae_cm", "sacg": "sacg_mae_cm",
           "improvement": "improvement_cm"}[rank_by]
    return sorted(frames, key=lambda row: (-row[key], row["identifier"]))[:top_k]


def save_figure(batch, output, path, identifier, error_limit):
    import numpy as np
    import torch

    from dataset import dataset_keys as keys
    from training.visualization import plt

    gt = batch[keys.HIGH_RES_DEPTH_IMG][0, 0].cpu().numpy()
    rgb = batch[keys.COLOR_IMG][0].permute(1, 2, 0).cpu().numpy()
    mask = batch.get(keys.VALID_MASK_IMG, torch.ones_like(batch[keys.HIGH_RES_DEPTH_IMG]))
    valid = (gt > 0.01) & np.isfinite(gt) & mask[0, 0].cpu().numpy().astype(bool)
    baseline = output["coarse_depth"][0, 0].cpu().numpy()
    sacg = output["refined_depth"][0, 0].cpu().numpy()
    if baseline.shape != gt.shape or sacg.shape != gt.shape:
        raise ValueError(f"Prediction and ground-truth shapes differ for {identifier}")
    if not valid.any() or not (np.isfinite(baseline[valid]).all() and np.isfinite(sacg[valid]).all()):
        raise ValueError(f"No valid depth comparison for {identifier}")
    base_error = np.abs(baseline - gt) * 100
    sacg_error = np.abs(sacg - gt) * 100
    reduction = np.where(valid, base_error - sacg_error, np.nan)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), layout="constrained")
    try:
        fig.suptitle(identifier)
        axes[0].imshow(rgb)
        axes[0].set_title("RGB")
        vmin, vmax = float(gt[valid].min()), float(gt[valid].max())
        titles = ["Ground truth", f"PromptDA · MAE {base_error[valid].mean():.2f} cm",
                  f"SACG · MAE {sacg_error[valid].mean():.2f} cm"]
        for ax, depth, title in zip(axes[1:4], [gt, baseline, sacg], titles):
            depth_plot = ax.imshow(np.where(valid, depth, np.nan), cmap="viridis",
                                   vmin=vmin, vmax=max(vmax, vmin + 1e-6))
            ax.set_title(title)
        fig.colorbar(depth_plot, ax=list(axes[1:4]), orientation="horizontal",
                     shrink=0.6, label="Depth (m)")
        change_plot = axes[4].imshow(reduction, cmap="RdBu", vmin=-error_limit, vmax=error_limit)
        axes[4].set_title("Error reduction")
        fig.colorbar(change_plot, ax=axes[4], orientation="horizontal",
                     label="cm (positive favors SACG)", extend="both")
        for ax in axes:
            ax.axis("off")
        fig.savefig(path, dpi=200)
    finally:
        plt.close(fig)


def render_frames(config, frames, output_dir, data_root, baseline_ckpt, error_limit):
    if not frames:
        return
    config = dict(config)
    if data_root is not None:
        config["data_root"] = str(data_root)
    if not Path(config["data_root"]).is_dir():
        raise FileNotFoundError(f"Dataset root missing: {config['data_root']}. Use --data-root.")
    if config.get("refiner", "sacg") != "sacg" or not config.get("sacg_ckpt"):
        raise ValueError("Rendering requires a saved SACG checkpoint.")
    checkpoint = ROOT / config["sacg_ckpt"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SACG checkpoint missing: {checkpoint}")

    import torch

    from compare_inference import build_transforms, move_batch_to_device
    from dataset import dataset_keys as keys
    from dataset.dataset import collate_fn
    from dataset.sacg_data import build_dataset
    from promptda.sacg import PromptDASACG

    dataset = build_dataset(SimpleNamespace(**config), split=config["split"],
                            max_samples=config["max_samples"], transform=build_transforms("val"))
    if config["dataset"] == "arkitscenes":
        indices = {f"{sample[0]}/{sample[1]}": i for i, sample in enumerate(dataset.samples)}
    else:
        indices = {sample[0]: i for i, sample in enumerate(dataset.samples)}
    missing = [row["identifier"] for row in frames if row["identifier"] not in indices]
    if missing:
        raise ValueError(f"Ranked frames missing from evaluation split: {', '.join(missing)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PromptDASACG.from_pretrained(
        encoder=config["encoder"], dpt_variant=config["dpt_variant"],
        promptda_ckpt=baseline_ckpt or config.get("baseline_ckpt"),
        sacg_ckpt=str(checkpoint), learnable_lidar=config.get("learnable_lidar", False),
        ablate_lidar=config.get("ablate_lidar", False), ablate_gate=config.get("ablate_gate", False),
    ).to(device).eval()

    if device.type == "cpu":
        from dinov2.layers import attention

        # The vendored DINOv2 fallback supports CPU tensors.
        attention.XFORMERS_AVAILABLE = False

    with torch.no_grad():
        for row in frames:
            identifier = row["identifier"]
            batch = move_batch_to_device(collate_fn([dataset[indices[identifier]]]), device)
            output = model(batch[keys.COLOR_IMG], batch[keys.LOW_RES_DEPTH_IMG])
            filename = identifier.removesuffix(".png").replace("/", "_")
            path = output_dir / f"{row['rank']:03d}_{filename}.png"
            save_figure(batch, output, path, identifier, error_limit)
            print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", default=DEFAULT_RUNS,
                        help="Comparison result directories containing per-frame metrics.")
    parser.add_argument("--rank-by", choices=["baseline", "sacg", "improvement"], default="baseline",
                        help="Rank descending by MAE or by PromptDA minus SACG MAE.")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/high_mae")
    parser.add_argument("--render", action="store_true", help="Run inference on selected frames and save PNGs.")
    parser.add_argument("--data-root", type=Path, help="Override the saved data root for a single run.")
    parser.add_argument("--baseline-ckpt", help="Override the saved PromptDA checkpoint.")
    parser.add_argument("--error-limit-cm", type=float, default=5.0,
                        help="Symmetric limit of the error-reduction color scale.")
    args = parser.parse_args()
    if args.top_k < 1 or not math.isfinite(args.error_limit_cm) or args.error_limit_cm <= 0:
        parser.error("top-k and error-limit-cm must be positive and finite")
    if args.data_root is not None and len(args.runs) != 1:
        parser.error("--data-root requires a single run")

    jobs = []
    for run in args.runs:
        config = json.loads((run / "comparison_results.json").read_text())["protocol"]["config"]
        output_dir = args.output_dir / run.name / args.rank_by
        output_dir.mkdir(parents=True, exist_ok=True)
        frames = rank_frames(run / "per_frame_metrics.json", args.rank_by, args.top_k)
        path = output_dir / "ranking.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "rank", "identifier", "baseline_mae_cm", "sacg_mae_cm", "improvement_cm",
            ])
            writer.writeheader()
            for rank, row in enumerate(frames, start=1):
                row["rank"] = rank
                writer.writerow(row)
        print(f"{config['dataset']}: saved {len(frames)} frames to {path}", flush=True)
        jobs.append((config, frames, output_dir))

    if args.render:
        failures = []
        for config, frames, output_dir in jobs:
            try:
                render_frames(config, frames, output_dir, args.data_root,
                              args.baseline_ckpt, args.error_limit_cm)
            except (OSError, ValueError, RuntimeError) as error:
                failures.append(f"{config['dataset']}: {error}")
        if failures:
            parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
