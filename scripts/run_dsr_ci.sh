#!/bin/bash
# DSR reproduction on CI: sample counts per policy follow Table IV; 5 runs per policy.
cd "${AUTOPL_DATA:?set AUTOPL_DATA to a clone of sensorlab/autopl}"
export PYTHONPATH="${DSO_HOME:?set DSO_HOME to a clone of cfortuna/deep-symbolic-optimization}/dso"
PY="${DSO_PYTHON:-python3}"
OUT="$(cd "$(dirname "$0")/.." && pwd)/results/dsr"
mkdir -p $OUT
$PY dso_experiments.py --dataset ci --policy risk_seeking  --n-samples 2000 --n-runs 5 --output-dir $OUT/rspg  > $OUT/rspg.log 2>&1
$PY dso_experiments.py --dataset ci --policy priority_queue --n-samples 3000 --n-runs 5 --output-dir $OUT/pqt  > $OUT/pqt.log 2>&1
$PY dso_experiments.py --dataset ci --policy vanilla        --n-samples 1000 --n-runs 5 --output-dir $OUT/vpg  > $OUT/vpg.log 2>&1
echo DONE > $OUT/done.flag
