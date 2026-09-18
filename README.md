# StreamNorm

Forward-only test-time adaptation that caches per-domain activation statistics
and corrects toward fixed source references in one frozen forward pass. No
gradients, optimizer, teacher, or stored examples.

## The method

Four components, every constant shared across benchmarks:

1. **Cached statistics.** Raw first and second moments per domain entry at the
   selected sites, updated at one per-sample rate `eta = 2e-4`, blended with
   the source reference by `a = min(0.9, n/(n+16384))`, zero for the first 256
   samples, so a cold entry reproduces the frozen model exactly.
2. **Three site types, one rule.** BatchNorm sites against their source
   buffers; ViT block outputs against a clean-source per-position reference at
   quarter strength (`VIT_LAMBDA 0.25`), LayerNorm untouched; and the
   classifier's input feature (`FINAL_SITE`, gate `w = 8`), which subsumes
   latent re-centering as a single-site special case.
3. **Label-free site selection.** A paired-agreement probe on unlabeled clean
   source images, penalized by a few-class content-contamination control, with
   its score averaged over 4 independent draws (`--draws 4`). One draw does not
   determine the selection.
4. **Domain routing.** A 12-dimensional wavelet signature retrieves a
   persistent entry, spawning past `TAU_NEW 1.0`, `K = 16` entries, LRU
   eviction, with a gated key update.

## Reproducing the paper

The released defaults *are* the reported method — no flags needed:

```bash
python ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/cifar10.yaml SEED 42
# CIFAR-10-C standard, seed 42 -> 72.58
```

Per-backbone site files and feature-site references are read from
`ckpt/ln_stats/`. Regenerate them with:

```bash
python calibrate_sites.py      --backbone {wrn,resnext,vit,resnet50} --n 1024 --draws 4 --contam-frac 0.05
python calibrate_vit_blocks.py --arch <timm-arch> --n 5000     # ViT per-position reference
python calibrate_final_site.py --backbone {wrn,resnext,vit,resnet50}   # feature-site reference
```

ImageNet calibration draws clean images from the **training** split
(`IMAGENET_CLEAN_ROOT`), so no clean counterpart of a test-stream image is used.

## Ablation flags

Every alternative reported in the paper is a flag, default off:
`SITE_GATES` (soft/restricted site gating), `SPAWN_INHERIT` and `HIER_PRIOR`
(hierarchical cache prior), `TRANSPORT affine` and `VIT_SCALE` (log-scale
transport), `EFF_COUNT` (effective-memory cap), `RESET_ON_REVISIT`
(retained-vs-reset control), `MODE neo` (single global entry, the matched cache
control), `ORACLE_ROUTE` (routing diagnostic).
