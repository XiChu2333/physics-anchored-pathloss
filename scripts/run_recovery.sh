#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/recovery logs
# noise sweep: sigma 0-12 dB, n = 1000, 8 seeds
for sg in 0 1 2 4 8 12; do
  for s in 0 1 2 3 4 5 6 7; do
    python3 src/recovery_kan.py --sigma $sg --n-train 1000 --seed $s --out results/recovery/noise_sg${sg}_s${s}.json >> logs/recovery.log 2>&1
  done
done
echo NOISE_DONE >> logs/recovery.log
# size sweep: sigma fixed at 4 dB, 6 seeds
for n in 200 500 2000 4000; do
  for s in 0 1 2 3 4 5; do
    python3 src/recovery_kan.py --sigma 4 --n-train $n --seed $s --out results/recovery/size_n${n}_s${s}.json >> logs/recovery.log 2>&1
  done
done
echo ALL_DONE > logs/recovery_done.flag
