# Evidence status and possible extensions

## Completed focused manuscript evidence
- [x] Three paired runs of proposed SACG (NoGateLoss) on ARKitScenes and local ScanNet++.
- [x] Three paired runs of the loss-matched NoGateNetwork control.
- [x] Three paired runs of the WithGateLoss control (original full objective).
- [x] Three-run frozen PromptDA comparisons.
- [x] Existing NoBoundary, FixedLiDAR and NoLiDARField results documented separately under their original nonzero gate regularization.
- [x] Paired evaluation frame manifests within each seed.
- [x] Trainable parameter counts derived from the ViT-L implementation.

The focused manuscript does not require new gradient-consistency, LiDAR-field, fixed-field or boundary-off ablations under the proposed objective. Those are intentionally deferred; no claim about the independent benefit of these components under the proposed objective is made.

## Remaining verification and optional future work
- Independent scene-held-out testing, fixed ScanNet++ data subsets across model seeds, and paired scene-level uncertainty intervals would support stronger generalization claims.
- Gate-input, boundary-off and DPT-feature controls, input- and capacity-matched ungated alternatives, gate statistics and applied-residual analysis are optional extensions for stronger mechanistic claims.
- Ground-truth depth-discontinuity analysis would be needed for geometric boundary preservation claims; RGB-edge-conditioned BoundaryAbsRel is not sufficient.
- Runtime, VRAM, positive-depth violations, LiDAR consistency, sensor-robustness evaluations, and a true fine-tuning baseline are optional extensions for deployment and efficiency claims.
- Confirm references, representative figures, authorship, target venue and template before submission.

Do not claim state of the art, calibrated confidence, geometric edge preservation, or superiority over alternative trained refiners. Results are validation-only; no unperformed experiment is described as completed.
