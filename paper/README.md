# SACG manuscript — NoGateLoss as the proposed method (December 2026)

This is a working, venue-neutral two-column LaTeX manuscript (not an official journal class).

Compile in `paper/` with:

```bash
latexmk -pdf -interaction=nonstopmode -file-line-error main.tex
```

**Proposed method:** SACG is the recorded NoGateLoss configuration: the learned gate, gradient-agreement cue, learned LiDAR-validity field and frozen DPT features are retained. The training objective is valid-pixel L1 plus RGB-edge-weighted boundary loss (weight 0.5); the gate-regularization weight is zero. This configuration directly matches the objective of the existing NoGateNetwork control.

**Primary evidence:** SACG reduces mean AbsRel relative to frozen PromptDA by 1.35% on ARKitScenes and 0.35% on the local ScanNet++ export, and mean L1 by 1.35% and 0.99%. Relative to the same residual architecture with G=1, the reductions in AbsRel are 0.70% and 1.03%; all five reported metrics favor SACG in all six paired comparisons.

**Focused ablations:** NoGateNetwork and the original WithGateLoss variant are the main architectural and loss controls. Earlier NoBoundary, NoLiDARField and FixedLiDAR results appear in the appendix under their original nonzero gate regularization. No new runs are assumed, and the paper does not attribute independent benefits to the gradient cue, validity field, or boundary supervision under the proposed objective.

**Evaluation scope:** The proposed adapter contains 58,499 trainable parameters, excluding frozen PromptDA. The manuscript focuses on the frozen backbone and matched SACG controls; it does not rank alternative trained refiners. Earlier experiments remain archived in the source repository.

The writing branch is `Lamns_V4_SACG` (uppercase V4). Experiment results were checked on `Lamns_v4_SACG` (lowercase v4), commit `544e9acc5302e7f7960e01c30f7d56dbc315b47e`. No checkpoints were rerun. NoGateLoss is chosen to align the proposed method with its direct architectural control, not because it maximizes all stored metrics.

The results are validation-only; ScanNet++ uses different 2,000-frame subsets for seeds 10/26/42. See SOURCE_MAP.md and EXPERIMENTS_TODO.md for evidence scope and optional extensions.
