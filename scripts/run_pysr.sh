#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/pysr logs
# 1) main control: the same noise grid as the KAN sweep, trig operators kept for fairness
for sg in 0 1 2 4 8 12; do
  for s in 0 1 2 3 4 5 6 7; do
    python3 src/recovery_pysr.py --sigma $sg --n-train 1000 --seed $s \
      --out results/pysr/noise_sg${sg}_s${s}.json >> logs/pysr.log 2>&1
  done
done
echo NOISE_DONE >> logs/pysr.log
# 2) training-set size sweep (sigma = 4 dB)
for n in 200 500 2000 4000; do
  for s in 0 1 2 3 4 5; do
    python3 src/recovery_pysr.py --sigma 4 --n-train $n --seed $s \
      --out results/pysr/size_n${n}_s${s}.json >> logs/pysr.log 2>&1
  done
done
echo SIZE_DONE >> logs/pysr.log
# 3) ablation: trigonometric operators removed from the library
for sg in 0 4 12; do
  for s in 0 1 2 3 4 5 6 7; do
    python3 src/recovery_pysr.py --sigma $sg --n-train 1000 --seed $s --no-trig \
      --out results/pysr/notrig_sg${sg}_s${s}.json >> logs/pysr.log 2>&1
  done
done
echo ALL_DONE > logs/pysr_done.flag
