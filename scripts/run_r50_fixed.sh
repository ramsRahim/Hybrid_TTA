#!/usr/bin/env bash
# Re-run the ResNet-50 corruption cells under CORRECT ImageNet normalization.
# The earlier r50_tinc_* numbers used imagenet_vit.yaml ([0.5,0.5,0.5]), which
# is the ViT-augreg normalization -- wrong for resnet50.a1_in1k. Those runs
# (ours 10.27, BN-adapt 13.66) are void.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
run () { local acfg=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/imagenet_inorm.yaml \
     OUTPUT_DIR output/protoneo/R50_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_blockset_compromise run_sitesel_validate run_rate_sweep; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done
echo "##### ResNet-50 / Tiny-ImageNet-C, correct normalization #####"
run protoneo r50_src            SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 $CORE ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
for P in 4.0 16.0 64.0 256.0; do
  run bnadapt r50_bnadapt_N${P} SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 ADAPTER.BNADAPT.PRIOR $P
done
for S in 42 43 44; do for M in 0.0 0.0004 0.0016; do
  run protoneo r50_std_m${M}_s${S}  SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  run protoneo r50_rec4_m${M}_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM $M
done; done
echo "########## R50 FIXED DONE ##########"
