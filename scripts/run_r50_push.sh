#!/usr/bin/env bash
# On BN backbones we sit at parity/behind BN-adapt (13.33 vs 14.91 on Tiny-IN-C;
# 31.78 vs 32.09 on ImageNet-R). Two untested levers, both implied by findings
# from tonight:
#  (a) the rate optimum tracks CLASS COUNT (arch-disentangle, 40 runs). ImageNet
#      has 200-1000 classes -- far past CIFAR-100 -- so eta should be well above
#      anything tried on ImageNet-R, where we only ever ran 4e-4.
#  (b) ResNet-50's 53 BN sites have NEVER been pruned; the site file that just
#      failed was the CIFAR ResNeXt one (wrong module names). Now calibrated.
# Also: warm-in prior only ever improved going UP, and stopped at 16384.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
SF="ckpt/ln_stats/sites_resnet50.pt"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/RP_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_c100_interact.sh" >/dev/null; do sleep 60; done
IR="SEED 42 TEST.BATCH_SIZE 64 MODEL.ARCH resnet50.a1_in1k"
TC="SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000"

echo "##### ImageNet-R: rate sweep (only 4e-4 was ever tried here) #####"
for M in 0.0004 0.0016 0.0064 0.0256; do
  run protoneo imagenet_r_inorm inr_m${M} $IR CORRUPTION.TYPE "$SINGLE" $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM $M
done
echo "##### ImageNet-R: calibrated sites x rate #####"
for M in 0.0016 0.0064; do for F in pixel style all; do
  run protoneo imagenet_r_inorm inr_m${M}_${F} $IR CORRUPTION.TYPE "$SINGLE" $CORE \
      ADAPTER.PROTONEO.DEEP_MOMENTUM $M ADAPTER.PROTONEO.SITE_FILE $SF ADAPTER.PROTONEO.SITE_FAMILY $F
done; done
echo "##### ImageNet-R recurring: ours vs BN-adapt (no baseline existed) #####"
for N in 64.0 256.0 512.0; do
  run bnadapt imagenet_r_inorm inrrec_bn_N${N} $IR CORRUPTION.TYPE "$INRREC" ADAPTER.BNADAPT.PRIOR $N
done
for M in 0.0016 0.0064; do
  run protoneo imagenet_r_inorm inrrec_m${M} $IR CORRUPTION.TYPE "$INRREC" $CORE \
      ADAPTER.PROTONEO.TAU_NEW 0.25 ADAPTER.PROTONEO.DEEP_MOMENTUM $M
done
echo "##### Tiny-ImageNet-C: higher prior + calibrated sites #####"
for P in 65536.0 262144.0; do
  run protoneo imagenet_inorm tinc_prior${P} $TC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0016 ADAPTER.PROTONEO.DEEP_PRIOR $P
done
for F in pixel all; do
  run protoneo imagenet_inorm tinc_${F} $TC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0016 \
      ADAPTER.PROTONEO.SITE_FILE $SF ADAPTER.PROTONEO.SITE_FAMILY $F
  run protoneo imagenet_inorm tinc_${F}_p65536 $TC $CORE ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0016 \
      ADAPTER.PROTONEO.DEEP_PRIOR 65536.0 ADAPTER.PROTONEO.SITE_FILE $SF ADAPTER.PROTONEO.SITE_FAMILY $F
done
echo "########## R50 PUSH DONE ##########"
