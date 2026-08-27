#!/usr/bin/env bash
# Evidence the expert review requires:
#  1. DUA (closest prior running-statistic method) on all CIFAR cells + R50
#  2. random matched-size site subsets (the missing control for the site table)
#  3. descriptor ablation re-measured on the FINAL method (was gen-1)
#  4. B=1 at the final derived-rate config
#  5. RoTTA rec4x5 seeds 43/44 (matched-seed uncertainty for the 0.15 claim)
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.AUTO_RATE True"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
REC5="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 5400 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/RV_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_petta run_reservoir; do while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done

echo "##### 1. DUA #####"
run dua cifar10  dua_c10_std   SEED 42
run dua cifar10  dua_c10_rec4  SEED 42 CORRUPTION.TYPE "$REC4"
run dua cifar10  dua_c10_rec5  SEED 42 CORRUPTION.TYPE "$REC5"
run dua cifar100 dua_c100_std  SEED 42
run dua cifar100 dua_c100_rec4 SEED 42 CORRUPTION.TYPE "$REC4"
run dua imagenet_inorm dua_r50_tinc SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000
run dua cifar10  dua_c10_b1 SEED 42 TEST.BATCH_SIZE 1 CORRUPTION.TYPE "$REC4"

echo "##### 2. random matched-size site subsets #####"
for D in 0 1 2; do
  run protoneo cifar100 c100_std_rand${D} SEED 42 $CORE \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext_rand${D}.pt
  run protoneo imagenet_inorm r50_tinc_rand${D} SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      $CORE ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnet50_rand${D}.pt
done

echo "##### 3. descriptor ablation, final method #####"
for SIG in wavelet chanstat; do
  run protoneo cifar10 sig_${SIG}_rec4  SEED 42 CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.SIGNATURE $SIG
  run protoneo cifar10 sig_${SIG}_rec5  SEED 42 CORRUPTION.TYPE "$REC5" $CORE ADAPTER.PROTONEO.SIGNATURE $SIG
done

echo "##### 4. B=1, final config #####"
run protoneo cifar10 b1_final SEED 42 TEST.BATCH_SIZE 1 CORRUPTION.TYPE "$REC4" $CORE

echo "##### 5. RoTTA rec4x5 seeds 43/44 #####"
for S in 43 44; do
  echo "=== rotta_rec5_s${S} ==="
  timeout 7200 $PY ptta.py -acfg configs/adapter/rotta.yaml -dcfg configs/dataset/cifar10.yaml \
     OUTPUT_DIR output/protoneo/RV_rotta_rec5_s${S} SEED $S CORRUPTION.TYPE "$REC5" 2>&1 | grep "Total Avg" || echo "  FAILED"
done
echo "########## REVIEW FIXES DONE ##########"
