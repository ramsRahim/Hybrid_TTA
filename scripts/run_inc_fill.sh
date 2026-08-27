#!/usr/bin/env bash
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
COMMON="DATA_DIR datasets_full TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 SEED 42"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 7200 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/INC_${name} $COMMON "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
# NEO / last-layer-only on ViT (the re-centering half of the decomposition)
run protoneo imagenet_vit vit_std_neo  ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.MODE neo ADAPTER.PROTONEO.AUTO_RATE True
run protoneo imagenet_vit vit_rec4_neo CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.MODE neo ADAPTER.PROTONEO.AUTO_RATE True
# ViT rec4 baselines
run t3a  imagenet_vit vit_rec4_t3a  CORRUPTION.TYPE "$REC4"
run lame imagenet_vit vit_rec4_lame CORRUPTION.TYPE "$REC4"
# R50 recurring baseline + source
run bnadapt  imagenet_inorm r50_rec4_bn_N256 CORRUPTION.TYPE "$REC4" ADAPTER.BNADAPT.PRIOR 256.0
run protoneo imagenet_inorm r50_rec4_src CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
echo "##### INC FILL DONE #####"
