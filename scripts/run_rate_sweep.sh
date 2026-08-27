#!/usr/bin/env bash
# THE core open knob. Measured so far (3 seeds, per-sample EMA rate eta):
#   c10_std : eta=0 -> 68.99 | 5e-5 -> 69.78 | 4e-4 -> 66.54   (interior optimum!)
#   c100_std: eta=0 -> 58.64 | 5e-5 -> 60.34 | 4e-4 -> 64.23   (monotonic UP in eta)
# So CIFAR-10 wants a long window and CIFAR-100 a short one, and CIFAR-100 may
# want one shorter still than anything tried. Sweep both directions on both
# datasets to find each optimum and see whether the curves ever cross.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/RS_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_blockset_compromise run_sitesel_validate; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done
for S in 42 43 44; do
 for M in 0.0 0.000025 0.00005 0.0001 0.0002 0.0004 0.0008 0.0016; do
  run cifar10  c10_std_m${M}_s${S}   SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  run cifar100 c100_std_m${M}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  run cifar10  c10_rec4_m${M}_s${S}  SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  run cifar100 c100_rec4_m${M}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $M
 done
done
echo "########## RATE SWEEP DONE ##########"
