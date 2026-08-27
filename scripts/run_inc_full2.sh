#!/usr/bin/env bash
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
cd /home/rahim/exp/Hybrid_TTA
$PY generate_imagenet_c.py --workers 14 --per-class 5 --corruptions \
  fog shot_noise defocus_blur contrast zoom_blur brightness \
  frost elastic_transform glass_blur gaussian_noise pixelate jpeg_compression impulse_noise
echo "##### GENERATION DONE #####"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto ADAPTER.PROTONEO.AUTO_RATE True"
COMMON="DATA_DIR datasets_full TEST.BATCH_SIZE 64 CORRUPTION.NUM_EX 5000 SEED 42"
run () { local acfg=$1 dcfg=$2 name=$3; shift 3; echo "=== ${name} ==="
  timeout 7200 $PY ptta.py -acfg configs/adapter/${acfg}.yaml -dcfg configs/dataset/${dcfg}.yaml \
     OUTPUT_DIR output/protoneo/INC_${name} $COMMON "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
echo "##### ViT-B/16 on full ImageNet-C #####"
run protoneo imagenet_vit vit_std_src  ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
run t3a      imagenet_vit vit_std_t3a
run lame     imagenet_vit vit_std_lame
run protoneo imagenet_vit vit_std_ours  $CORE ADAPTER.PROTONEO.VIT_BLOCKS "[2,3,4,5,6,8,9]"
run protoneo imagenet_vit vit_rec4_src  CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
run protoneo imagenet_vit vit_rec4_ours CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.VIT_BLOCKS "[2,3,4,5,6,8,9]"
echo "##### ResNet-50 on full ImageNet-C #####"
run protoneo imagenet_inorm r50_std_src ADAPTER.PROTONEO.DEEP False ADAPTER.PROTONEO.LAMBDA_FIXED 1.0
for N in 64.0 256.0 1024.0; do run bnadapt imagenet_inorm r50_std_bn_N${N} ADAPTER.BNADAPT.PRIOR $N; done
run dua      imagenet_inorm r50_std_dua
run protoneo imagenet_inorm r50_std_ours  $CORE ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnet50.pt ADAPTER.PROTONEO.SITE_FAMILY all
run protoneo imagenet_inorm r50_rec4_ours CORRUPTION.TYPE "$REC4" $CORE ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnet50.pt ADAPTER.PROTONEO.SITE_FAMILY all
echo "########## INC FULL DONE ##########"
