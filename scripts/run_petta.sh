#!/usr/bin/env bash
set -u
cd /tmp/claude-1001/-home-rahim-exp-Hybrid-TTA/3aff5ce3-d8df-4d85-8a8a-cd5aa50b998d/scratchpad/petta
PY=/home/rahim/miniconda3/envs/rotta/bin/python
run () { local a=$1 d=$2 n=$3; echo "=== petta_${n} ==="
  timeout 5400 $PY main.py -acfg configs/adapter/ours/$a.yaml -dcfg configs/dataset/ours/$d.yaml     OUTPUT_DIR outputs/OURS_$n 2>&1 | grep -viP "it/s|it\]" | tail -22; }
run petta_c10  c10_std   c10_std
run petta_c10  c10_rec4  c10_rec4
run petta_c10  c10_rec5  c10_rec5
run petta_c100 c100_std  c100_std
run petta_c100 c100_rec4 c100_rec4
echo "##### PETTA DONE #####"
