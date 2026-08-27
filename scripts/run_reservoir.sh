#!/usr/bin/env bash
set -u
cd /tmp/claude-1001/-home-rahim-exp-Hybrid-TTA/3aff5ce3-d8df-4d85-8a8a-cd5aa50b998d/scratchpad/ReservoirTTA
export RTTA_GAMMA=0.1
PY=/home/rahim/miniconda3/envs/rotta/bin/python
while pgrep -x -f "bash run_petta.sh" >/dev/null; do sleep 60; done
for cfg in c10_std_tentres c10_rec4_tentres c10_rec5_tentres c100_std_tentres c100_rec4_tentres            c10_std_eatares c10_rec4_eatares c10_rec5_eatares c100_std_eatares c100_rec4_eatares; do
  echo "=== ${cfg} ==="
  timeout 5400 $PY test_time.py --cfg cfgs/ours/${cfg}.yaml 2>&1 | grep -P "mean avg error|Mean avg error" | tail -3
done
echo "##### RESERVOIR DONE #####"
