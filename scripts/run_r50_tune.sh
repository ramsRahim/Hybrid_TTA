#!/usr/bin/env bash
# ResNet-50 loses to BN-adapt (13.44 vs 14.47) on Tiny-ImageNet-C, but the
# config was never tuned for it: only 7 prototypes spawn for 15 domains (router
# merging corruptions), and BOTH our rate curve and BN-adapt's prior curve were
# still climbing at the edge of the sweep. Screen the knobs at seed 42, then
# confirm. Also fills in the ImageNet-R ResNet-50 baselines, which are missing.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
A="MODEL.ARCH resnet50.a1_in1k"
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/RT_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_arch_disentangle.sh" >/dev/null; do sleep 60; done
TINC="SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000"

echo "##### BN-adapt: find its TRUE best prior (was still rising at N=256) #####"
for N in 512.0 1024.0 4096.0; do run bnadapt imagenet_inorm bn_N${N} $TINC ADAPTER.BNADAPT.PRIOR $N; done

echo "##### ours: rate x warm-in prior screen #####"
for M in 0.0016 0.0032 0.0064; do for P in 16384.0 4096.0 1024.0; do
  run protoneo imagenet_inorm rate${M}_prior${P} $TINC $CORE \
      ADAPTER.PROTONEO.DEEP_MOMENTUM $M ADAPTER.PROTONEO.DEEP_PRIOR $P
done; done

echo "##### ours: routing granularity + global control + blend cap #####"
for T in 0.5 0.25; do
  run protoneo imagenet_inorm tau${T} $TINC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0032 \
      ADAPTER.PROTONEO.DEEP_PRIOR 4096.0 ADAPTER.PROTONEO.TAU_NEW $T
done
run protoneo imagenet_inorm globalmode $TINC $CORE ADAPTER.PROTONEO.MODE neo \
    ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0032 ADAPTER.PROTONEO.DEEP_PRIOR 4096.0
for W in 0.95 0.99; do
  run protoneo imagenet_inorm maxw${W} $TINC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0032 \
      ADAPTER.PROTONEO.DEEP_PRIOR 4096.0 ADAPTER.PROTONEO.DEEP_MAX_WEIGHT $W
done
run protoneo imagenet_inorm sitepix $TINC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0032 \
    ADAPTER.PROTONEO.DEEP_PRIOR 4096.0 ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt

echo "##### ImageNet-R / ResNet-50 baselines (ours already at 31.78 / 33.23) #####"
IR="SEED 42 TEST.BATCH_SIZE 64 $A CORRUPTION.TYPE $SINGLE"
run protoneo imagenet_r_inorm inr_src $IR ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
for N in 16.0 64.0 256.0 1024.0; do run bnadapt imagenet_r_inorm inr_bn_N${N} $IR ADAPTER.BNADAPT.PRIOR $N; done
run t3a  imagenet_r_inorm inr_t3a  $IR
run lame imagenet_r_inorm inr_lame $IR
echo "########## R50 TUNE DONE ##########"
