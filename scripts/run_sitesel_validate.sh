#!/usr/bin/env bash
# Does the label-free site selection actually PAY, on each backbone?
#  - CIFAR-100: 13 of 31 ResNeXt sites score net-negative and have never been
#    pruned. Hypothesis: cumulative averaging hurts CIFAR-100 because it FREEZES
#    those contaminated sites, where an EMA keeps refreshing them. If so, pruning
#    should help cumulative much more than it helps EMA -- and may close the
#    CIFAR-10/CIFAR-100 estimator split that is currently blocking one default.
#  - ViT: does the calibrated set beat the hand-picked block range on its own
#    shift family? (pixel-calibrated on corruption, style-calibrated on rendition)
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/SS_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_final_all run_estimator_arm run_c100_imagenet run_blockset_compromise; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done

echo "##### CIFAR-100 site pruning x estimator, 3 seeds #####"
for S in 42 43 44; do for M in "cum 0.0" "ema 0.0004"; do
  set -- $M; TAG=$1; MOM=$2
  for F in pixel all; do
    run cifar100 c100_std_site${F}_${TAG}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM \
        ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY $F
    run cifar100 c100_rec4_site${F}_${TAG}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM \
        ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY $F
  done
done; done

echo "##### CIFAR-10 pixel-calibrated sites, 3 seeds #####"
for S in 42 43 44; do
  run cifar10 c10_std_sitepixel_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0 \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run cifar10 c10_rec4_sitepixel_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0 \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
done

echo "##### ViT calibrated sets vs hand-picked ranges, 3 seeds #####"
for S in 42 43 44; do
  # pixel-calibrated {2,3,4,5,6,8,9} on corruption; compare to [3..11] = 34.50 / 30.49
  run imagenet_vit tinc_std_calpix_s${S}  SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0 ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 \
      ADAPTER.PROTONEO.VIT_BLOCKS "[2,3,4,5,6,8,9]"
  run imagenet_vit tinc_rec4_calpix_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0 ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 \
      ADAPTER.PROTONEO.VIT_BLOCKS "[2,3,4,5,6,8,9]"
  # style-calibrated {8,9,11} on rendition; compare to [8..11] = 45.24 / 47.64
  run imagenet_r_vit inr_single_calsty_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.TYPE "$SINGLE" \
      ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0 ADAPTER.PROTONEO.VIT_BLOCKS "[8,9,11]"
  run imagenet_r_vit inr_rec_calsty_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.TYPE "$INRREC" \
      ADAPTER.PROTONEO.TAU_NEW 0.25 ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0 ADAPTER.PROTONEO.VIT_BLOCKS "[8,9,11]"
done
echo "########## SITE SELECTION VALIDATION DONE ##########"
