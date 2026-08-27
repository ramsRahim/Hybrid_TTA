# StreamNorm: Forward-Only Test-Time Adaptation by Streaming Activation Statistics

Forward-only test-time adaptation that caches running activation statistics
per domain -- at BatchNorm sites on CNNs, at residual-stream block outputs on
ViT -- and normalizes with a blend of cached and reference statistics. No
gradients, no optimizer, no teacher, no stored samples; works at batch size 1.

Key components (all label-free):
- **Site selection**: `calibrate_sites.py` scores candidate sites by a
  paired-agreement probe on unlabeled clean images.
- **Estimator rate**: predicted online from the perplexity of the model's own
  cumulative prediction marginal (`ADAPTER.PROTONEO.AUTO_RATE True`).
- **Domain conditioning**: a wavelet-signature-routed cache so recurring
  domains resume instead of restart; spawn threshold self-calibrates with
  `ADAPTER.PROTONEO.TAU_MODE auto`.
- **ViT reference**: `calibrate_vit_blocks.py` computes clean per-position
  block statistics once, offline, from unlabeled source images.

## Run
```bash
python ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/cifar10.yaml \
    OUTPUT_DIR output/demo ADAPTER.PROTONEO.AUTO_RATE True
```
The method lives in `core/adapter/protoneo.py`; defaults and documentation of
every knob are in `core/configs/defaults.py`. Evaluated under the PTTA
protocol (RoTTA, CVPR 2023); baselines (T3A, LAME, BN-adapt, DUA, Tent,
RoTTA) are included in `core/adapter/`.
