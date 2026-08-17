#!/bin/bash
# Stream A: extend the scorecard datasets to 20 seeds
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/kan logs
# indoor / outdoor: seeds 0-9 already exist, add 10-19
for s in 10 11 12 13 14 15 16 17 18 19; do
  python3 src/kan_repro_multi.py --dataset indoor  --seed $s --out results/kan/indoor_s$s.json  >> logs/seedsA.log 2>&1
  python3 src/kan_repro_multi.py --dataset outdoor --seed $s --out results/kan/outdoor_s$s.json >> logs/seedsA.log 2>&1
done
echo A_EMPIRICAL_DONE >> logs/seedsA.log
# ABG: seeds 42,0,1,2,7 already exist, add 3-6 and 8-19
for s in 3 4 5 6 8 9 10 11 12 13 14 15 16 17 18 19; do
  python3 src/kan_repro_multi.py --dataset abg --seed $s --out results/kan/abg_s$s.json >> logs/seedsA.log 2>&1
done
echo A_ALL_DONE > logs/seedsA_done.flag
