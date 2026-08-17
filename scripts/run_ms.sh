#!/bin/bash
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
mkdir -p results/stability logs
for ds in indoor outdoor; do
  for s in $(seq 10 49); do
    python3 src/anchored.py --dataset $ds --variant strict --seed $s \
      --out results/stability/${ds}_s${s}.json >> logs/ms.log 2>&1
  done
done
echo DONE > logs/ms_done.flag
