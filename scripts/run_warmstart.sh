#!/usr/bin/env bash
# The warm-in PRIOR sweep refuted the cold-start hypothesis in its first form
# (lowering n0 made c10_std worse, 70.22 -> 67.97). But that knob speeds warm-up
# from SOURCE; it cannot fix the fact that each new domain starts AT source. This
# is the other form: warm-start a new domain from the stream-wide running
# estimate. Single-pass streams should gain most, recurring least -- and if the
# gain shows up anywhere else, the hypothesis is wrong again.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SF100="ckpt/ln_stats/sites_resnext.pt"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/WS_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for S in 42 43 44; do
 for W in 0.0 0.25 0.5 0.75 1.0; do
  run cifar10  c10_std_w${W}_s${S}   SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0001  ADAPTER.PROTONEO.SPAWN_INHERIT $W
  run cifar10  c10_rec4_w${W}_s${S}  SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM 0.00005 ADAPTER.PROTONEO.SPAWN_INHERIT $W
  run cifar100 c100_std_w${W}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0008 ADAPTER.PROTONEO.SPAWN_INHERIT $W \
      ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
  run cifar100 c100_rec4_w${W}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0004 \
      ADAPTER.PROTONEO.DEEP_PRIOR 4096.0 ADAPTER.PROTONEO.SPAWN_INHERIT $W \
      ADAPTER.PROTONEO.SITE_FILE $SF100 ADAPTER.PROTONEO.SITE_FAMILY pixel
 done
done
echo "##### control: recurring stream should gain LEAST if the story is right #####"
for S in 42 43 44; do for W in 0.0 0.5; do
  run cifar10 c10_rec5_w${W}_s${S} SEED $S CORRUPTION.TYPE "$REC5" ADAPTER.PROTONEO.DEEP_MOMENTUM 0.00005 ADAPTER.PROTONEO.SPAWN_INHERIT $W
done; done
echo "########## WARMSTART DONE ##########"
