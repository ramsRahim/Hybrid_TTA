#!/usr/bin/env bash
# global-cache (MODE neo) counterpart of every main-table cell, final config
# (derived rate), for the conditioning paragraph. Seed 42.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE neo ADAPTER.PROTONEO.AUTO_RATE True"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SF100="ckpt/ln_stats/sites_resnext.pt"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/GC_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
run cifar10  g_c10_std   SEED 42
run cifar10  g_c10_rec4  SEED 42 CORRUPTION.TYPE "$REC4"
run cifar10  g_c10_rec5  SEED 42 CORRUPTION.TYPE "$REC5"
run cifar100 g_c100_std  SEED 42 ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
run cifar100 g_c100_rec4 SEED 42 CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_PRIOR 4096.0 \
    ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
echo "##### GLOBAL CELLS DONE #####"
# appended: +propagation rows of tab:iid at the final config (never measured there)
PCORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.AUTO_RATE True ADAPTER.PROTONEO.LAME_KNN 5"
echo "=== prop_corr ==="
timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/cifar10.yaml \
  OUTPUT_DIR output/protoneo/GC_prop_corr SEED 42 $PCORE 2>&1 | grep "Total Avg" || echo "  FAILED"
echo "=== prop_iid ==="
timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/cifar10.yaml \
  OUTPUT_DIR output/protoneo/GC_prop_iid SEED 42 LOADER.SAMPLER.TYPE iid $PCORE 2>&1 | grep "Total Avg" || echo "  FAILED"
echo "##### PROP ROWS DONE #####"
