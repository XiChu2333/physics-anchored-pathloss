#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p results/kan logs
for s in 0 1 2 3 4 5 6 7 8; do
  python3 src/kan_repro_multi.py --dataset indoor --seed $s --out results/kan/indoor_s$s.json >> logs/indoor.log 2>&1
done
for s in 42 0 1 2 3 4 5 6 7 8; do
  python3 src/kan_repro_multi.py --dataset outdoor --seed $s --out results/kan/outdoor_s$s.json >> logs/outdoor.log 2>&1
done
for s in 42 0 1 2 7; do
  python3 src/kan_repro_multi.py --dataset abg --seed $s --out results/kan/abg_s$s.json >> logs/abg.log 2>&1
done
echo DONE > logs/batch_done.flag
