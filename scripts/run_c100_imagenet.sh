#!/usr/bin/env bash
# 1) CIFAR-100 estimator diagnosis: EMA beats cumulative there (64.2 vs 58.6)
#    -- is EMA's edge genuine adaptation or exploitation of the correlated
#    class mixture? The i.i.d. control decides: if the edge evaporates when
#    label ORDER is shuffled, EMA is tracking the label mix, not the domain.
# 2) ImageNet coverage on the BN side: ResNet-50 on Tiny-ImageNet-C and
#    ImageNet-R, both estimators, with BN-adapt as the reference.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.DEEP_MAX_WEIGHT 0.9"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/CI_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_final_all.sh" >/dev/null || pgrep -x -f "bash run_estimator_arm.sh" >/dev/null; do sleep 60; done

echo "##### 1. C100 estimator x sampler factorial, 3 seeds #####"
for S in 42 43 44; do for M in "ema 0.0004" "cum 0.0"; do
  set -- $M; TAG=$1; MOM=$2
  run cifar100 c100_std_${TAG}_corr_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
  run cifar100 c100_std_${TAG}_iid_s${S}   SEED $S LOADER.SAMPLER.TYPE iid ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
  run cifar100 c100_rec4_${TAG}_corr_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
done; done

echo "##### 2. ResNet-50 ImageNet block (Tiny-ImageNet-C + ImageNet-R) #####"
for S in 42 43; do for M in "ema 0.0004" "cum 0.0"; do
  set -- $M; TAG=$1; MOM=$2
  run imagenet_vit   r50_tinc_std_${TAG}_s${S}  SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      MODEL.ARCH resnet50.a1_in1k ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
  run imagenet_vit   r50_tinc_rec4_${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      CORRUPTION.TYPE "$REC4" MODEL.ARCH resnet50.a1_in1k ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
  run imagenet_r_inorm r50_inr_single_${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 \
      MODEL.ARCH resnet50.a1_in1k CORRUPTION.TYPE "$SINGLE" ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
  run imagenet_r_inorm r50_inr_rec_${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 \
      MODEL.ARCH resnet50.a1_in1k CORRUPTION.TYPE "$INRREC" ADAPTER.PROTONEO.TAU_NEW 0.25 \
      ADAPTER.PROTONEO.DEEP_MOMENTUM $MOM
done; done
# BN-adapt reference on the same ResNet-50 cells (best-of two priors)
for P in 4.0 256.0; do
  echo "=== r50_tinc_std_bnadapt_N${P} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/bnadapt.yaml -dcfg configs/dataset/imagenet_vit.yaml \
     OUTPUT_DIR output/protoneo/CI_r50_tinc_bnadapt_N${P} SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
     MODEL.ARCH resnet50.a1_in1k ADAPTER.BNADAPT.PRIOR $P 2>&1 | grep "Total Avg" || echo "  FAILED"
done
echo "##### C100+IMAGENET BLOCK DONE #####"
