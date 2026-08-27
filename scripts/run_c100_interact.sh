#!/usr/bin/env bash
# The two CIFAR-100 gains found so far were measured SEPARATELY: site pruning
# (+1.77 at eta=4e-4) and the rate sweep (best eta=8e-4 at full sites). They may
# not add. Measure the interaction, and check whether eta=2e-4 -- the best single
# compromise across all four CIFAR cells (worst-case loss 1.04) -- survives
# pruning, which would give ONE config for both datasets.
set -u
PY=/home/rahim/miniconda3/envs/rotta/bin/python
CORE="ADAPTER.PROTONEO.DEEP True ADAPTER.PROTONEO.MODE proto"
REC4="['gaussian_noise','fog','motion_blur','contrast','gaussian_noise','fog','motion_blur','contrast']"
run () { local ds=$1 name=$2; shift 2; echo "=== ${name} ==="
  timeout 3600 $PY ptta.py -acfg configs/adapter/protoneo.yaml -dcfg configs/dataset/${ds}.yaml \
     OUTPUT_DIR output/protoneo/CX_${name} $CORE "$@" 2>&1 | grep -E "Total Avg" || echo "  FAILED"; }
for s in run_arch_disentangle run_r50_tune; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done
for S in 42 43 44; do
 for M in 0.0002 0.0004 0.0008 0.0016; do
  run cifar100 c100_std_pix_m${M}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $M \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run cifar100 c100_rec4_pix_m${M}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $M \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_resnext.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
 done
 # does eta=2e-4 hold on CIFAR-10 with pruning too? (pruning cost c10 ~1 pt at eta=0)
 for M in 0.0001 0.0002; do
  run cifar10 c10_std_pix_m${M}_s${S}  SEED $S ADAPTER.PROTONEO.DEEP_MOMENTUM $M \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
  run cifar10 c10_rec4_pix_m${M}_s${S} SEED $S CORRUPTION.TYPE "$REC4" ADAPTER.PROTONEO.DEEP_MOMENTUM $M \
      ADAPTER.PROTONEO.SITE_FILE ckpt/ln_stats/sites_wrn.pt ADAPTER.PROTONEO.SITE_FAMILY pixel
 done
done
echo "########## C100 INTERACTION DONE ##########"
