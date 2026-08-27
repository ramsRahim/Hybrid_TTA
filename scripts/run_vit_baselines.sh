#!/usr/bin/env bash
# The ViT rows of the results table have no baselines: ViT ImageNet-C has no
# source/T3A/LAME run at all, and ImageNet-R single has only source. BN-adapt is
# genuinely N/A on ViT (no BatchNorm) -- which is the point of those rows -- but
# the forward-only baselines that DO apply must be there or the cells are unusable.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
SINGLE="['sketch','painting','cartoon','tattoo','sculpture','origami']"
INRREC="['sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo','sketch','painting','cartoon','tattoo']"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/VB_${name} "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
TC="SEED 42 TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000"
IR="SEED 42 TEST.BATCH_SIZE 64"
echo "##### ViT Tiny-ImageNet-C #####"
run protoneo imagenet_vit tinc_std_src  $TC ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
run protoneo imagenet_vit tinc_rec4_src $TC CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
run t3a  imagenet_vit tinc_std_t3a  $TC
run lame imagenet_vit tinc_std_lame $TC
run t3a  imagenet_vit tinc_rec4_t3a  $TC CORRUPTION.TYPE "$REC4"
run lame imagenet_vit tinc_rec4_lame $TC CORRUPTION.TYPE "$REC4"
echo "##### ViT ImageNet-R #####"
run t3a  imagenet_r_vit inr_single_t3a  $IR CORRUPTION.TYPE "$SINGLE"
run lame imagenet_r_vit inr_single_lame $IR CORRUPTION.TYPE "$SINGLE"
run lame imagenet_r_vit inr_rec_lame    $IR CORRUPTION.TYPE "$INRREC"
run t3a  imagenet_r_vit inr_rec_t3a     $IR CORRUPTION.TYPE "$INRREC"
run protoneo imagenet_r_vit inr_rec_src $IR CORRUPTION.TYPE "$INRREC" ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
echo "########## VIT BASELINES DONE ##########"
