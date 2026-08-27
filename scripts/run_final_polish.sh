#!/usr/bin/env bash
# 1) i.i.d. control at the FINAL config (probe sites + predicted rate) -- the
#    current tab:iid rows are the all-sites configuration
# 2) ViT cost measurement (idle GPU required; the headline architecture has no
#    latency/state row yet)
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.AUTO_RATE True ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel"
run () { local name=$1; shift; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/cifar10.yaml \
     OUTPUT_DIR output/protoneo/FP_${name} SEED 42 "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
echo "##### 1. iid control, final config #####"
run iid_corr $CORE
run iid_iid  $CORE LOADER.SAMPLER.TYPE iid
run prop_corr $CORE ADAPTER.PROTONEO.LAME_KNN 5
run prop_iid  $CORE ADAPTER.PROTONEO.LAME_KNN 5 LOADER.SAMPLER.TYPE iid
echo "##### 2. ViT cost (imagenet_vit dataset, B=64) #####"
$PY bench_cost.py --dataset imagenet_vit --batch 64 --batches 40 2>&1 | tail -10
echo "########## FINAL POLISH RUNS DONE ##########"
