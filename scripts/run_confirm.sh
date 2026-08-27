#!/usr/bin/env bash
# Confirm the ResNet-50 winners at 3 seeds (they were single-seed screens), push
# the rate a little further since it was still helping, and RERUN the CIFAR
# BN-adapt baseline -- the stored b7_* runs read 27.73 on c10 std, far below
# source, so they are broken and cannot go in a table.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
SF="ckpt/ln_stats/sites_resnet50.pt"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/CF_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_prior_sweep.sh" >/dev/null; do sleep 60; done
IR="TEST.BATCH_SIZE 64 MODEL.ARCH resnet50.a1_in1k"
TC="TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000"
for S in 42 43 44; do
  run protoneo imagenet_inorm   tinc_all_m0.0016_s${S} SEED $S $TC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0016 \
      ADAPTER.PROTONEO.SITE_FILE $SF ADAPTER.PROTONEO.SITE_FAMILY all
  run protoneo imagenet_inorm   tinc_all_m0.0064_s${S} SEED $S $TC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0064 \
      ADAPTER.PROTONEO.SITE_FILE $SF ADAPTER.PROTONEO.SITE_FAMILY all
  run protoneo imagenet_r_inorm inr_m0.0016_s${S} SEED $S $IR CORRUPTION.TYPE "$SINGLE" $CORE \
      ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0016
  run protoneo imagenet_r_inorm inrrec_m0.0016_s${S} SEED $S $IR CORRUPTION.TYPE "$INRREC" $CORE \
      ADAPTER.PROTONEO.TAU_NEW 0.25 ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0016
done
echo "##### CIFAR BN-adapt baseline, prior swept (stored runs are broken) #####"
for N in 1.0 4.0 16.0 64.0 256.0; do
  run bnadapt cifar10  c10_std_bn_N${N}  SEED 42 ADAPTER.BNADAPT.PRIOR $N
  run bnadapt cifar10  c10_rec4_bn_N${N} SEED 42 CORRUPTION.TYPE "$REC4" ADAPTER.BNADAPT.PRIOR $N
  run bnadapt cifar100 c100_std_bn_N${N} SEED 42 ADAPTER.BNADAPT.PRIOR $N
  run bnadapt cifar100 c100_rec4_bn_N${N} SEED 42 CORRUPTION.TYPE "$REC4" ADAPTER.BNADAPT.PRIOR $N
done
echo "########## CONFIRM DONE ##########"
