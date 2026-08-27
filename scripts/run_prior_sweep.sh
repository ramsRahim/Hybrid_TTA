#!/usr/bin/env bash
# CIFAR-10 STANDARD is our weakest CIFAR cell: 70.22 vs RoTTA 76.20 (-6.0),
# while on rec4 we are level (75.76 vs 76.41) and on rec4x5 we lead. The
# asymmetry points straight at warm-in: DEEP_PRIOR=16384 with 10k samples per
# domain caps the blend at a=10000/26384=0.38, so on a SINGLE pass over 15
# distinct corruptions the cache never warms up. Recurring streams revisit each
# domain and do warm up -- which is exactly the pattern we see. The prior was
# last tuned at the old EMA rate; retune it jointly with the new rate.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/PS_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_r50_push.sh" >/dev/null; do sleep 60; done
for S in 42 43 44; do
 for P in 16384.0 4096.0 1024.0 256.0; do
  run cifar10  c10_std_p${P}_s${S}   SEED $S ADAPTER.PROTONEO.DEEP_PRIOR $P ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0001
  run cifar10  c10_rec4_p${P}_s${S}  SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_PRIOR $P ADAPTER.PROTONEO.DEEP_MOMENTUM 0.00005
  run cifar100 c100_std_p${P}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_PRIOR $P ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0008 \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run cifar100 c100_rec4_p${P}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_PRIOR $P ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0004 \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
 done
done
echo "########## PRIOR SWEEP DONE ##########"
