#!/usr/bin/env bash
# 1) AUTO-TAU validation: does med + 4*MAD of the first 100 retrieval distances
#    reproduce the hand-set thresholds (1.0 on CIFAR, 0.25 on ImageNet-R)
#    and their accuracy, with no per-benchmark knob?
# 2) UNIFORM PROBE: apply the site probe's selection on EVERY backbone,
#    including WRN where it costs ~1.3 -- the price of a method with no
#    label-informed per-backbone decisions. Measures the final consistent config.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.AUTO_RATE True"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 7200 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/AT_${name} "$@" 2>&1 | grep -E "Total Avg|auto tau_new" || echo "  FAILED"; }
echo "##### 1. auto-tau #####"
for S in 42 43; do
  run protoneo cifar10 c10_rec4_autotau_s${S} SEED $S CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.TAU_MODE auto
  run protoneo cifar10 c10_rec5_autotau_s${S} SEED $S CORRUPTION.TYPE "$REC5" $CORE ADAPTER.PROTONEO.TAU_MODE auto
  run protoneo cifar100 c100_rec4_autotau_s${S} SEED $S CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.TAU_MODE auto \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run protoneo imagenet_r_vit inr_rec_autotau_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.TYPE "$INRREC" \
      $CORE ADAPTER.PROTONEO.TAU_MODE auto ADAPTER.PROTONEO.VIT_BLOCKS "[8,9,10,11]"
  run protoneo imagenet_r_vit inr_single_autotau_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.TYPE "$SINGLE" \
      $CORE ADAPTER.PROTONEO.TAU_MODE auto ADAPTER.PROTONEO.VIT_BLOCKS "[8,9,10,11]"
done
echo "##### 2. uniform probe on WRN (the honest c10 config) #####"
for S in 42 43 44; do
  run protoneo cifar10 c10_std_upix_s${S}  SEED $S $CORE ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run protoneo cifar10 c10_rec4_upix_s${S} SEED $S CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run protoneo cifar10 c10_rec5_upix_s${S} SEED $S CORRUPTION.TYPE "$REC5" $CORE ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
done
echo "########## AUTOTAU+UNIFORM DONE ##########"
