# Reproducing the ProtoNEO results

Every number in `paper/main.tex` and `ProtoNEO_Method.md` comes from a run
directory under `output/protoneo/<name>/log.txt`. This file maps each table
to the command that produced it.

## Setup

```bash
conda activate rotta                     # python 3.9, torch 2.1.0+cu121
ln -s /path/to/CIFAR-10-C   datasets/CIFAR-10-C
ln -s /path/to/CIFAR-100-C  datasets/CIFAR-100-C
ln -s /path/to/ImageNet-C   datasets/ImageNet-C      # Tiny-ImageNet-C, 64x64
ln -s /path/to/imagenet-r   datasets/imagenet-r
ln -s /path/to/robustbench_ckpt ckpt
```

ImageNet-R and Tiny-ImageNet-C label images by ImageNet-1k index, which
requires the 1000-class ImageNet train directory for the wnid ordering.
Point `IMAGENET_TRAIN_DIR` at it if it is not in the default location
(see `core/data/datasets/imagenet_c.py`).

## Collecting results

```bash
python collect_results.py --root output/protoneo   # per-run CSV
python aggregate_seeds.py --prefix b3_             # mean +/- std, revisits
python make_figures.py                             # paper/fig_revisit.pdf
```

`aggregate_seeds.py` also prints the first-vs-last accuracy of each
repeated domain, which is the revisit analysis used throughout.

## Table-by-table

| result | script / command |
|---|---|
| Fig. 1 (motivation) | `output/VIT_BASE.txt`, `output/RATE_SWEEP.txt`; rebuilt by the figure block in the session notes |
| Tab. main (all cells, derived rate) | `bash scripts/run_autorate.sh` (AR_*) |
| Rate-law table | `scripts/run_autorate.sh` vs `scripts/run_rate_sweep.sh` oracles |
| Site-selection table | `python calibrate_sites.py --backbone {wrn,resnext,resnet50,vit}` + `scripts/run_review_fixes.sh` (random controls) |
| BN-adapt prior sweep | `scripts/run_confirm.sh` + `scripts/run_bn_extend.sh` |
| DUA | `bash scripts/run_dua.sh` |
| PeTTA (official repo, our streams) | scratchpad/petta: `bash scripts/run_petta.sh`, `scripts/run_petta_c100.sh` |
| ReservoirTTA (official repo + PTTA patch) | scratchpad/ReservoirTTA: `bash scripts/run_reservoir.sh` (RTTA_GAMMA=0.1) |
| Recurrence figure (fig_revisit) | per-visit rows of `AR_c10_rec5_s42` and `GC_g_c10_rec5` logs |
| Descriptor ablation | `scripts/run_review_fixes.sh` (sig_* runs) |
| Batch-size / B=1 | FINAL_ALL block B + `RV_b1_final` |
| i.i.d. control | FINAL_ALL block C + `GC_ours_iid`, `GC_prop_*` |
| Ablations | FINAL_ALL block D + `scripts/run_warmstart.sh`, exponent rows of `scripts/run_autorate.sh` |
