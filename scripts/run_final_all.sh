#!/usr/bin/env bash
# FULL VALIDATION SUITE — every table rebuilt from one method configuration.
# Every varied setting is pinned on the command line; nothing relies on a
# default that might move mid-sweep.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"

run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/FA_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }

echo "########## A. CIFAR main cells, a_max sweep, 3 seeds ##########"
for S in 42 43 44; do for A in 0.9 0.7; do
  run cifar10  c10_std_a${A}_s${S}   SEED $S ADAPTER.PROTONEO.DEEP_MAX_WEIGHT $A
  run cifar10  c10_rec4_a${A}_s${S}  SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MAX_WEIGHT $A
  run cifar10  c10_rec5_a${A}_s${S}  SEED $S CORRUPTION.TYPE "$REC5" ADAPTER.PROTONEO.DEEP_MAX_WEIGHT $A
  run cifar100 c100_std_a${A}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MAX_WEIGHT $A
  run cifar100 c100_rec4_a${A}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MAX_WEIGHT $A
done; done

echo "########## B. batch-size invariance, final config ##########"
for B in 128 64 16 1; do
  run cifar10 bsz${B} SEED 42 TEST.BATCH_SIZE $B CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MAX_WEIGHT 0.9
done

echo "########## C. adapt-vs-exploit control, final config, 3 seeds ##########"
for S in 42 43 44; do
  run cifar10 iid_ours_s${S}  SEED $S LOADER.SAMPLER.TYPE iid ADAPTER.PROTONEO.DEEP_MAX_WEIGHT 0.9
  run cifar10 corr_ours_s${S} SEED $S ADAPTER.PROTONEO.DEEP_MAX_WEIGHT 0.9
done

echo "########## D. ablations on rec4x5 (seed 42) ##########"
run cifar10 abl_ema      SEED 42 CORRUPTION.TYPE "$REC5" ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0004
run cifar10 abl_global   SEED 42 CORRUPTION.TYPE "$REC5" ADAPTER.PROTONEO.MODE neo
run cifar10 abl_shallow  SEED 42 CORRUPTION.TYPE "$REC5" ADAPTER.PROTONEO.DEEP False
run cifar10 abl_sitefile SEED 42 CORRUPTION.TYPE "$REC5" ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt

echo "########## E. ViT: block-set adjudication, 3 seeds ##########"
for S in 42 43 44; do for BL in "[3,4,5,6,7,8,9,10,11]:b3_11" "[8,9,10,11]:b8_11"; do
  BLOCKS="${BL%%:*}"; TAG="${BL##*:}"
  run imagenet_vit   vit_tinc_std_${TAG}_s${S}  SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "$BLOCKS"
  run imagenet_vit   vit_tinc_rec4_${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "$BLOCKS"
  run imagenet_r_vit vit_inr_single_${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 \
      CORRUPTION.TYPE "$SINGLE" ADAPTER.PROTONEO.VIT_BLOCKS "$BLOCKS"
  run imagenet_r_vit vit_inr_rec_${TAG}_s${S}   SEED $S TEST.BATCH_SIZE 64 \
      CORRUPTION.TYPE "$INRREC" ADAPTER.PROTONEO.TAU_NEW 0.25 ADAPTER.PROTONEO.VIT_BLOCKS "$BLOCKS"
done; done
echo "########## DONE ##########"
