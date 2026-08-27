#!/usr/bin/env bash
# Block E showed corruption prefers [3-11] and rendition prefers [8-11], by
# 1.1-2.5 points each way. Before building per-domain site selection, test the
# cheap escape: does a middle set recover most of BOTH? An earlier sweep hinted
# it might -- b5_11 scored 35.63 vs b3_11's 35.82 on corruption (0.19 apart),
# so the early blocks 3-4 may contribute almost nothing even where they win.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.DEEP_MOMENTUM 0.0"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/BC_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
while pgrep -x -f "bash run_final_all.sh" >/dev/null || pgrep -x -f "bash run_estimator_arm.sh" >/dev/null \
   || pgrep -x -f "bash run_c100_imagenet.sh" >/dev/null; do sleep 60; done
for S in 42 43 44; do
 for B in "5_11 [5,6,7,8,9,10,11]" "6_11 [6,7,8,9,10,11]"; do
  set -- $B; TAG=$1; BL=$2
  run imagenet_vit   tinc_std_b${TAG}_s${S}  SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "$BL"
  run imagenet_vit   tinc_rec4_b${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 \
      CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.VIT_REF_DEGRADE 64 ADAPTER.PROTONEO.VIT_BLOCKS "$BL"
  run imagenet_r_vit inr_single_b${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 \
      CORRUPTION.TYPE "$SINGLE" ADAPTER.PROTONEO.VIT_BLOCKS "$BL"
  run imagenet_r_vit inr_rec_b${TAG}_s${S} SEED $S TEST.BATCH_SIZE 64 \
      CORRUPTION.TYPE "$INRREC" ADAPTER.PROTONEO.TAU_NEW 0.25 ADAPTER.PROTONEO.VIT_BLOCKS "$BL"
 done
done
echo "########## BLOCKSET COMPROMISE DONE ##########"
