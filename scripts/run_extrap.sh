#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
mkdir -p results/extrapolation logs
for ds in indoor outdoor; do
  for sp in interp extrap_far extrap_near; do
    for s in 0 1 2; do
      python3 src/extrapolation.py --dataset $ds --split $sp --seed $s \
        --out results/extrapolation/${ds}_${sp}_s${s}.json >> logs/extrap.log 2>&1
    done
  done
done
echo DONE > logs/extrap_done.flag
