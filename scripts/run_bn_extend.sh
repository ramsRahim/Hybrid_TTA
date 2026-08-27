#!/usr/bin/env bash
# BN-adapt's CIFAR curve was still climbing at N=256 (c10_std 44.51, c100_std
# 61.77), so its true peak is unknown and it is our closest forward-only rival.
# As N->inf BN-adapt -> source, so the peak must be found before any table.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/bnadapt.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/BX_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_warmstart.sh" >/dev/null; do sleep 60; done
for N in 1024.0 4096.0 16384.0; do
  run cifar10  c10_std_bn_N${N}   SEED 42 ADAPTER.BNADAPT.PRIOR $N
  run cifar10  c10_rec4_bn_N${N}  SEED 42 CORRUPTION.TYPE "$REC4" ADAPTER.BNADAPT.PRIOR $N
  run cifar100 c100_std_bn_N${N}  SEED 42 ADAPTER.BNADAPT.PRIOR $N
  run cifar100 c100_rec4_bn_N${N} SEED 42 CORRUPTION.TYPE "$REC4" ADAPTER.BNADAPT.PRIOR $N
done
echo "########## BN EXTEND DONE ##########"
