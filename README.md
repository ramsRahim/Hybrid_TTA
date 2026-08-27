# StreamNorm: Forward-Only Test-Time Adaptation by Streaming Activation Statistics

Code for the StreamNorm paper (working name; adapter is registered as
`protoneo`). Forward-only TTA that caches running activation statistics per
domain — at BatchNorm sites on CNNs, at residual-stream block outputs on
ViT — with a label-free site probe, a predicted estimator rate, and a
signature-conditioned domain cache. Evaluated under the PTTA protocol
(RoTTA, CVPR 2023).

## Layout
- `ptta.py` — evaluation entry point
- `core/` — adapters (`core/adapter/protoneo.py` is the method), data, configs
- `configs/` — adapter and dataset configs
- `calibrate_sites.py` / `calibrate_vit_blocks.py` — label-free site probe and
  clean ViT reference statistics
- `generate_imagenet_c.py` — build full-resolution ImageNet-C from ImageNet val
- `scripts/` — the run scripts behind every table (see `REPRODUCE.md`)
- `third_party_repro/` — patches + configs to reproduce PeTTA and ReservoirTTA
  from their official repos under the same protocol
- `paper/` — manuscript source and figures

## Quick start
```bash
python ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/cifar10.yaml \
    OUTPUT_DIR output/demo ADAPTER.PROTONEO.AUTO_RATE True
```
See `REPRODUCE.md` for the table-by-table mapping.
