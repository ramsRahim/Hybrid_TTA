#!/usr/bin/env bash
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
run () { local dcfg=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 5400 $PY ptta.py -acfg configs/adapter/dua.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/RV_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_review_fixes run_petta_c100; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done
run cifar10  dua_c10_std   SEED 42
run cifar10  dua_c10_rec4  SEED 42 CORRUPTION.TYPE "$REC4"
run cifar10  dua_c10_rec5  SEED 42 CORRUPTION.TYPE "$REC5"
run cifar100 dua_c100_std  SEED 42
run cifar100 dua_c100_rec4 SEED 42 CORRUPTION.TYPE "$REC4"
run imagenet_inorm dua_r50_tinc SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000
run cifar10  dua_c10_b1 SEED 42 TEST.BATCH_SIZE 1 CORRUPTION.TYPE "$REC4"
echo "##### DUA DONE #####"
