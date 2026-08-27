#!/usr/bin/env bash
# CONFOUND: c10 runs WRN-28-10 "Standard", c100 runs ResNeXt-AugMix. So the
# estimator-rate difference between them (c10 wants eta~5e-5, c100 wants >=4e-4)
# could be class count OR architecture OR the AugMix recipe -- all three vary
# together. Hold the recipe fixed (AugMix) and cross dataset x architecture.
# If the optimum tracks the ARCH column, the class-count story is wrong.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/AD_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_rate_sweep run_r50_fixed; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done
for S in 42 43; do
 for A in Hendrycks2020AugMix_WRN Hendrycks2020AugMix_ResNeXt; do
  for M in 0.0 0.00005 0.0002 0.0004 0.0016; do
   run cifar10  c10_${A}_m${M}_s${S}  SEED $S MODEL.ARCH $A ADAPTER.PROTONEO.DEEP_MOMENTUM $M
   run cifar100 c100_${A}_m${M}_s${S} SEED $S MODEL.ARCH $A ADAPTER.PROTONEO.DEEP_MOMENTUM $M
  done
 done
done
echo "########## ARCH DISENTANGLE DONE ##########"
