#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
mkdir -p results/anchored_recovery logs
for bb in simple full; do
  for sg in 0 1 2 4 8 12; do
    for s in 0 1 2 3 4; do
      python3 src/anchored_recovery.py --backbone $bb --sigma $sg --seed $s \
        --out results/anchored_recovery/${bb}_sg${sg}_s${s}.json >> logs/anchrec.log 2>&1
    done
  done
done
echo DONE > logs/anchrec_done.flag
