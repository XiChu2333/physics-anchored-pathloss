#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
mkdir -p results/anchored logs
for ds in indoor outdoor; do
  for v in strict flexible; do
    for s in 0 1 2 3 4 5 6 7 8 9; do
      python3 src/anchored.py --dataset $ds --variant $v --seed $s \
        --out results/anchored/${ds}_${v}_s${s}.json >> logs/anch.log 2>&1
    done
  done
done
echo DONE > logs/anch_done.flag
