# SACGv2 implementation and verification status

This is an experimental implementation, not a validated replacement. No validation-set model selection or test-set evaluation has been performed. Do not compare its synthetic test results with published metrics.

## Verified from this checkout

* `SACGModule` refines RGB, coarse depth and the hooked DPT tensor through three 3x3 Conv/BatchNorm/ReLU blocks and a 3x3 output convolution (9x9 nominal receptive field). It does not supply the signed sparse metric residual to that network.
* NoGateLoss (`gate_weight=0`) retains a sigmoid gate. Its input is RGB/depth gradient consistency, a learned filtered sparse validity field, and coarse depth. The learned 31x31 filter has signed trainable weights, followed by per-image min/max scaling; it is not a normalized measurement interpolator. Both it and the refinement/gate convolutions use zero padding. These facts do not prove the cause of a measured bias or border artifact.
* ScanNet++ reads prompt and ground truth with the same configurable scale (default 1000 stored units per metre), resizes RGB and target, but leaves the prompt at its native resolution. Correct residual alignment assumes the source prompt and RGB are already registered to the same field of view; this requires independent calibration validation. PromptDA normalizes the prompt and denormalizes its output with the same per-frame extrema. ARKit loader also uses a millimetre-to-metre conversion.
* The hook `depth_head.scratch.output_conv1` sees `features/2` channels (128 for ViT-L). DPT resizes that tensor to output resolution with bilinear `align_corners=True`. Patch-grid origin and correction bias have not been established.
* The named visualization script, appendix path and `results/depth_refinement_vis` artifacts were absent in this checkout. Their figures, claimed bias and boundary metrics could not be inspected.

## Implemented engineering prototype

`promptda/sacg_v2.py` leaves the baseline intact. Sparse residuals are sampled at sparse pixel centres using bilinear coarse depth, clipped in metres, and splatted to corresponding output pixels without filling holes. Collisions are averaged. The binary mask distinguishes missing data from zero residual. This geometric mapping does not compensate for differing camera intrinsics, extrinsics, crops or misregistration. Maximum sparse depth and clipping are configurable; they should be calibrated on training data. The backbone itself rejects empty and nonfinite prompts; empty/invalid handling tested here applies to the standalone adapter, not the frozen PromptDA wrapper.

For input Bx3xHxW and sparse Bx1xhxw:

```text
PromptDA frozen -> coarse Bx1xHxW, DPT Bx128xhfxwf (ViT-L)
sparse + coarse -> residual, validity Bx1xHxW each
DPT -> 1x1 projection -> GN -> 3x3 refinement -> resize Bx16xHxW
RGB + coarse + residual + validity + DPT -> stem Bx32xHxW
 -> stride-2 Bx32xH/2xW/2 -> stride-2 Bx32xH/4xW/4
 -> 3x3 dilations 1,2,4,8 -> resize + full-resolution skip -> 3x3 fusion
 -> zero-initialized 3x3 output -> bounded correction x learned gate -> refined depth
```

The longest convolutional path has a nominal 133-pixel receptive field before accounting for interpolation support; bilinear upsampling adds up to one quarter-resolution sample of support. GroupNorm also couples spatial locations statistically, so the strict functional receptive field is global. The adapter has 86,851 trainable parameters with ViT-L features (original learnable-filter SACG: 58,499). The cost of full-resolution fusion and the 31x31 confidence filter has not been profiled; MACs, GPU memory and latency are unmeasured. The learned filter preserves baseline signed-weight/min-max semantics with replicate padding; it is not density normalized. The gate retains the baseline three conceptual inputs, but uses the splatted output mask, rather than filtering the native mask before resize; this and normalization changes mean it is not an exact gate-preserving ablation. Baseline Sobel gradient computation still uses its original padding and may affect the gate near borders.

The new loss supplies masked metric L1, valid-pair multiscale depth gradients, optional AbsRel and optional correction Huber penalty. Scale comparisons use strided samples, not area-averaged maps. It has no RGB-edge weighting or gate supervision. A positive output floor preserves positive depth for positive inputs, and the log variant bounds its exponent. Normalization, feature use/projection, residual input, multiscale, gate, raw sparse input, weights, and correction formulation are switches. E0 remains the original trainer; the requested strictly cumulative E1–E5 variants are **not implemented** and should not be inferred from these switches. In particular, the new gate and architecture differ from E0, and there is no v2 RGB-edge loss option. No claims about which change works are possible without controlled experiments.

## Validation and remaining work

Five CPU unit tests passed with temporary import stubs for the unavailable `huggingface_hub` and `skimage`; they exercise standalone tensors and a dummy frozen backbone, not actual model or dataset inference. A synthetic 32x32 constant-offset fit reduced MAE from 0.200 to 0.0063 m after 40 optimizer steps; this is an optimization smoke test, not dataset overfitting or evidence of generalization. Save/load and odd-size tests passed. The test environment's PyTorch reported CUDA unavailable, and the default interpreter lacked required dependencies. No real-data smoke test, measured border statistics, checkpoint compatibility with full training, per-scene confidence intervals, diagnostic plots, cost profiling or experiment matrix was completed. `compare_inference.py` and the visualization pipeline do not yet support SACGv2. Existing results and checkpoints were not modified.

To test in the project environment:

```bash
python -m unittest discover -s tests -p test_sacg_v2.py -v
python training/train_sacg.py --refiner sacgv2 --dataset scannetpp --encoder vitl --run_name sacgv2_smoke_unique --max_samples 4 --max_val_samples 2 --num_iter 2 --eval_freq 2 --log_freq 1 --batch_size 1 --num_workers 0 --use_wandb False --num_visuals 0
```

Use a new `--run_name` and output directory for each run: the existing trainer can overwrite checkpoints in a reused directory. Keep the original split manifests, seed, resolution, PromptDA checkpoint and budget fixed. The v2 default is an engineering candidate, not a selected E8 result. Implement the missing cumulative variants and comparison diagnostics, verify registration and the data mask/range, run real-data overfitting and training smoke tests, then run validation-only E0–E9 and independent ablations before selecting a configuration. Test-set use must wait until selection is complete.

## Research interpretation

Verified: architecture, unit conversions, baseline no-gate-loss semantics and padding behavior in source. Plausible but unconfirmed: negative correction bias from BatchNorm, patch-grid artifacts from DPT, border effects from padding, and gains from residual guidance. Engineering fixes: explicit masked metric guidance, configurable correction and loss, zero initialization and multiscale context. Potential research contribution, still untested: sparse signed metric guidance plus multiscale context improves paired frame reliability of frozen PromptDA.
