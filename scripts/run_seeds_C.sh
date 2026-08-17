#!/bin/bash
# Stream C: extend the CI scorecard to 20 seeds (Table III configuration, steps=300)
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/kan logs
# seeds 42, 0 and 7 already exist; add 1-6 and 8-19
for s in 1 2 3 4 5 6 8 9 10 11 12 13 14 15 16 17 18 19; do
  python3 src/kan_repro_ci.py --steps 300 --seed $s --out results/kan/full_seed$s.json >> logs/seedsC.log 2>&1
done
echo C_DONE > logs/seedsC_done.flag
