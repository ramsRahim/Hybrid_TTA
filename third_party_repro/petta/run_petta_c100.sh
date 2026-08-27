#!/usr/bin/env bash
set -u
cd /tmp/claude-1001/-home-rahim-exp-Hybrid-TTA/3aff5ce3-d8df-4d85-8a8a-cd5aa50b998d/scratchpad/petta
PY=/home/rahim/miniconda3/envs/rotta/bin/python
for s in run_reservoir run_review_fixes; do
  while pgrep -x -f "bash $s.sh" >/dev/null; do sleep 60; done; done
for n in c100_std c100_rec4; do
  echo "=== petta_${n} ==="
  timeout 7200 $PY main.py -acfg configs/adapter/ours/petta_c100.yaml -dcfg configs/dataset/ours/$n.yaml     OUTPUT_DIR outputs/OURS_$n 2>&1 | grep -viP "it/s|it\]" | tail -6
  cat outputs/OURS_$n/*.csv 2>/dev/null | tail -2
done
echo "##### PETTA C100 DONE #####"
