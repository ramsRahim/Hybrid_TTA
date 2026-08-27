#!/usr/bin/env bash
# Full validation of the DERIVED rate: eta = 5e-5 * (C_eff/10)^1.5, where C_eff
# is the perplexity of the cumulative predicted-class marginal -- observable
# online with no labels. Probe runs: CIFAR-10 C_eff=10.0, CIFAR-100 C_eff=99.5
# (true 10 and 100), accuracy within 0.6 of oracle-tuned; ViT +1.40 OVER it.
# Every cell here must be compared to its own oracle-tuned number.
# ViT hit the RATE_MAX clamp, so the ceiling is swept too.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.AUTO_RATE True"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
SF100="ckpt/ln_stats/sites_resnext.pt"; SF50="ckpt/ln_stats/sites_resnet50.pt"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/AR_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for S in 42 43 44; do
  run protoneo cifar10  c10_std_s${S}   SEED $S $CORE
  run protoneo cifar10  c10_rec4_s${S}  SEED $S CORRUPTION.TYPE "$REC4" $CORE
  run protoneo cifar10  c10_rec5_s${S}  SEED $S CORRUPTION.TYPE "$REC5" $CORE
  run protoneo cifar100 c100_std_s${S}  SEED $S $CORE ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
  run protoneo cifar100 c100_rec4_s${S} SEED $S CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.DEEP_PRIOR 4096.0 \
      ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
  # ViT -- the architecture that matters most
  run protoneo imagenet_vit   vit_tinc_std_s${S}  SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 $CORE \
      ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "[5,6,7,8,9,10,11]"
  run protoneo imagenet_vit   vit_tinc_rec4_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "[3,4,5,6,7,8,9,10,11]"
  run protoneo imagenet_r_vit vit_inr_single_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.TYPE "$SINGLE" $CORE \
      ADAPTER.PROTONEO.VIT_BLOCKS "[8,9,10,11]"
  run protoneo imagenet_r_vit vit_inr_rec_s${S}   SEED $S TEST.BATCH_SIZE 64 CORRUPTION.TYPE "$INRREC" $CORE \
      ADAPTER.PROTONEO.TAU_NEW 0.25 ADAPTER.PROTONEO.VIT_BLOCKS "[8,9,10,11]"
  # ResNet-50
  run protoneo imagenet_inorm   r50_tinc_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 $CORE \
      ADAPTER.PROTONEO.SITE_FILE $SF50 ADAPTER.PROTONEO.SITE_FAMILY all
  run protoneo imagenet_r_inorm r50_inr_s${S}  SEED $S TEST.BATCH_SIZE 64 MODEL.ARCH resnet50.a1_in1k \
      CORRUPTION.TYPE "$SINGLE" $CORE
done
echo "##### RATE_MAX ceiling: ViT clamped at 1e-2, so the cap is doing work #####"
for MX in 0.02 0.04; do
  run protoneo imagenet_vit vit_tinc_std_max${MX} SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 $CORE \
      ADAPTER.PROTONEO.RATE_MAX $MX ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "[5,6,7,8,9,10,11]"
done
echo "##### exponent sensitivity: is 1.5 special, or is any monotone rule fine? #####"
for E in 1.0 1.25 1.75 2.0; do
  run protoneo cifar10  c10_std_exp${E}  SEED 42 $CORE ADAPTER.PROTONEO.RATE_EXP $E
  run protoneo cifar100 c100_std_exp${E} SEED 42 $CORE ADAPTER.PROTONEO.RATE_EXP $E \
      ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
done
echo "########## AUTORATE DONE ##########"
