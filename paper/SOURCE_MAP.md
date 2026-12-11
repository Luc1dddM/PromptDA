# SACG manuscript: evidence and source map (updated December 2026)

Source-of-truth experiment branch: `Lamns_v4_SACG` (lowercase v4), commit `544e9acc5302e7f7960e01c30f7d56dbc315b47e`. Writing branch: `Lamns_V4_SACG` (uppercase V4). These are different Git refs.

Implementation: `promptda/sacg.py` (`SACGModule`, `SimpleRefinementModule`, `SACGLoss`); training: `training/train_sacg.py`; evaluation: `compare_inference.py`; metrics: `training/metrics.py`.

Explicit constant-gate launch scripts: `scripts/run_arkitscenes_no_gate_network_explicit.sh` and `scripts/run_scannetpp_no_gate_network_explicit.sh`.

Every line below denotes a seed-dependent path with `{seed}` replaced by 10, 26 or 42, unless indicated otherwise. All evaluation files cited here live on the experiment branch, not the writing branch.

- ARKitScenes SACG-NoBoundary: `results/sacg_arkitscenes_ablation_no_boundary_fair_v1_seed_{seed}/comparison_results.json`.
- ScanNet++ SACG-NoBoundary: `results/sacg_scannetpp_ablation_no_boundary_fair_v1_seed_{seed}/comparison_results.json`.
- ARKitScenes no gate *network* (`G=1`): `results/sacg_arkitscenes_ablation_no_gate_network_fair_v1_seed_{seed}/comparison_results.json`.
- ScanNet++ no gate *network* (`G=1`): `results/sacg_scannetpp_ablation_no_gate_network_fair_v1_seed_{seed}/comparison_results.json`.
- ARKitScenes proposed SACG (no gate *loss*, learned gate retained): `results/sacg_arkitscenes_ablation_no_gate_fair_v1_seed_{seed}/comparison_results.json`.
- ScanNet++ proposed SACG (no gate *loss*, learned gate retained): `results/sacg_scannetpp_ablation_no_gate_fair_v1_seed_{seed}/comparison_results.json`.
- Archived Simple CNN ARKitScenes (outside the present manuscript): `results/simple_refiner_arkitscenes_fair_v1_seed_{seed}/comparison_results.json`.
- Archived Simple CNN ScanNet++ (outside the present manuscript): `results/simple_refiner_scannetpp_20k_fair_v1_seed_{seed}/comparison_results.json`.
- Full-objective SACG ARKitScenes: `results/arkit_sacg_all_fair_v1_seed_{seed}_learnable/comparison_results.json`.
- Full-objective SACG ScanNet++: `results/scannetpp_20k_fair_v1_seed_{seed}_learnable/comparison_results.json`.
- Additional LiDAR gate-field controls: corresponding `fixed_lidar` and `no_lidar` ablation folders.

The matched gate-network attribution now compares **the proposed SACG (NoGateLoss)** versus NoGateNetwork under the proposed boundary-weighted objective (boundary weight 0.5, gate weight 0). The original full-objective runs are the WithGateLoss ablation. NoBoundary, FixedLiDAR and NoLiDARField are appendix-only experiments under nonzero gate regularization, not objective-matched ablations of the proposed method. Parameter counts are derived from the ViT-L head architecture in `promptda/sacg.py` and `promptda/model/config.py`: 58,499 for SACG (56,929 residual + 609 gate + 961 LiDAR filter) and 60,313 for Simple CNN.

ARKitScenes 5,599-frame evaluation manifest is identical for all seeds. ScanNet++ uses 2,000 frames per seed; `data_seed=seed`, so subsets differ among seed runs. All metrics are per-image means aggregated across frames and then averaged across three runs. We have not independently rerun model checkpoints for this revision.
