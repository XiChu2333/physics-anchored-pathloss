#!/bin/bash
# Stream B: extend the D3 recovery sweep to 20 seeds at the key noise levels
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/recovery results/pysr logs
# 1) KAN recovery at sigma 0/4/12: add seeds 8-19 (8 -> 20 per point)
for sg in 0 4 12; do
  for s in 8 9 10 11 12 13 14 15 16 17 18 19; do
    python3 src/recovery_kan.py --sigma $sg --n-train 1000 --seed $s \
      --out results/recovery/noise_sg${sg}_s${s}.json >> logs/seedsB.log 2>&1
  done
done
echo B_KAN_REC_DONE >> logs/seedsB.log
# 2) the same extension for PySR
for sg in 0 4 12; do
  for s in 8 9 10 11 12 13 14 15 16 17 18 19; do
    python3 src/recovery_pysr.py --sigma $sg --n-train 1000 --seed $s \
      --out results/pysr/noise_sg${sg}_s${s}.json >> logs/seedsB.log 2>&1
  done
done
echo B_ALL_DONE > logs/seedsB_done.flag
