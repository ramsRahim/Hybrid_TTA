#!/usr/bin/env bash
# The cumulative average is better on CIFAR-10 and worse on CIFAR-100, so
# the estimator is a real knob, not a settled default. Fill in the missing
# EMA arm on every cell so both are measured everywhere at 3 seeds.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.DEEP_MAX_WEIGHT 0.9"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/EA_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_final_all.sh" >/dev/null; do sleep 60; done
# intermediate EMA rates: does anything between 0 (cumulative) and 4e-4 win both?
for S in 42 43 44; do for M in 0.0004 0.00005; do
  run cifar100 c100_std_m${M}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  run cifar100 c100_rec4_m${M}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  run cifar10  c10_std_m${M}_s${S}   SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $M
done; done
# ViT arm: the block-set sweep in the main suite runs cumulative-average only
for S in 42 43; do
  run imagenet_vit   vit_tinc_std_ema_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "[3,4,5,6,7,8,9,10,11]" \
      ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0004
  run imagenet_r_vit vit_inr_single_ema_s${S} SEED $S TEST.BATCH_SIZE 64 \
      CORRUPTION.TYPE "$SINGLE" ADAPTER.PROTONEO.VIT_BLOCKS "[3,4,5,6,7,8,9,10,11]" \
      ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0004
done
echo "########## ESTIMATOR ARM DONE ##########"
