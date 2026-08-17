# Trustworthy Pathloss Model Discovery

Reproduction of, and extensions to, **"Automated Modeling Method for Pathloss Model Discovery"**
(Anaqreh, Chou, Bertalanič, Mohorčič, Lagkas and Fortuna, *IEEE Transactions on Mobile Computing*,
2026; code at [sensorlab/autopl](https://github.com/sensorlab/autopl)).

This repository contains everything needed to reproduce the original results, the trustworthiness
evaluation we built on top of them, and the physics-anchored discovery method we propose. All
**503 discovery runs** reported in the paper are included as raw JSON records.

## What is here

| Result | Where |
|---|---|
| Reproduction of the published KAN and DSR results | `src/kan_repro_*.py`, `results/kan`, `results/dsr` |
| Trustworthiness scorecard (validity, stability, complexity) | `src/scorecard.py` |
| Ground-truth recovery sweep (KAN and PySR) | `src/recovery_kan.py`, `src/recovery_pysr.py`, `results/recovery`, `results/pysr` |
| Physics-anchored discovery on measured data | `src/anchored.py`, `results/anchored` |
| Closed-loop recovery of the anchored method | `src/anchored_recovery.py`, `results/anchored_recovery` |
| Structural stability (consensus and template selection) | `src/stability.py`, `src/stability_bootstrap.py`, `results/stability` |
| Extrapolation study | `src/extrapolation.py`, `results/extrapolation` |
| Figures (vector PDF) and their source data | `figures/` |
| Manuscript | `paper/` |
| Reproduction notes and pitfalls | `docs/REPRODUCTION.md` |

## Main findings

1. The published results reproduce. Seven of eight KAN entries and all three DSR policies fall
   within one standard deviation of the published means.
2. On the two measured datasets, **40 of 40 runs** of the published pipeline return a physically
   invalid expression. Indoor expressions reach `R² = 0.756` while satisfying monotonicity in
   frequency on only 10% of the input domain; the outdoor expression contains no distance term.
3. On synthetic data with a known target, **240 discovery runs recover the correct structure 4
   times**. Increasing the training set twentyfold leaves recovery at zero. PySR under the same
   protocol recovers 0 of 108, so this is not an artefact of one implementation.
4. No monotone model can exceed `R² = 0.198` on the outdoor dataset (the *monotone ceiling*),
   while the published method reports `0.707`.
5. Physics-anchored discovery is valid in 100% of runs, returns the same structure in 30 of 30
   bootstrap resamples, recovers the true synthetic model in 30 of 30 runs at every noise level
   tested, and recovers the free-space constant as `-147.55 dB` against a true `-147.55 dB`.
6. Under distance extrapolation the anchored model degrades by a factor of 1.08 against 6.11 for
   gradient boosting.

## Installation

The KAN, DSR and PySR pipelines have incompatible dependencies and need separate environments.

### KAN / anchored / analysis (main environment)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-kan.txt
```

### PySR

```bash
pip install -r requirements-pysr.txt      # into the same environment is fine
```

PySR downloads a Julia runtime on first import. If the automatic download fails a checksum,
install Julia 1.11 manually and put it on `PATH` (see `docs/REPRODUCTION.md`, PITFALL-11).

### DSR (optional, separate environment)

```bash
python3.11 -m venv .venv-dso && source .venv-dso/bin/activate
pip install "numpy<1.24" "cython<3"
git clone https://github.com/cfortuna/deep-symbolic-optimization
pip install -e deep-symbolic-optimization/dso
pip install openpyxl
export DSO_HOME=$PWD/deep-symbolic-optimization
export PYTHONPATH=$DSO_HOME/dso
```

### Data

The measurement and synthetic-parameter files come from the original repository:

```bash
git clone https://github.com/sensorlab/autopl data/autopl
export AUTOPL_DATA=$PWD/data/autopl
```

`AUTOPL_DATA` defaults to `data/autopl` if unset.

## Running

```bash
# Reproduce the published KAN results
python src/kan_repro_ci.py --steps 300 --seed 42 --out results/kan/ci_s42.json
python src/kan_repro_multi.py --dataset indoor --seed 0 --out results/kan/indoor_s0.json

# Trustworthiness scorecard over archived runs
python src/scorecard.py

# Ground-truth recovery sweep
python src/recovery_kan.py  --sigma 4 --n-train 1000 --seed 0 --out results/recovery/x.json
python src/recovery_pysr.py --sigma 4 --n-train 1000 --seed 0 --out results/pysr/x.json

# Physics-anchored discovery
python src/anchored.py --dataset indoor --variant flexible --seed 0 --out results/anchored/x.json
python src/anchored_recovery.py --backbone simple --sigma 4 --seed 0

# Structural stability
python src/stability.py --mode templates
python src/stability_bootstrap.py

# Extrapolation
python src/extrapolation.py --dataset indoor --split extrap_far --seed 0 --out results/extrapolation/x.json

# Figures (vector PDF)
python figures/plot_recovery.py
```

Batch drivers for the full sweeps are in `scripts/`. They expect to be run from the repository
root and write into `results/`. The complete study takes roughly eight CPU-hours on two cores;
a single KAN run is one to five minutes, a PySR run about thirty seconds.

## Notes

* All figures are vector PDF. No rasterised plots.
* Every configuration is run at least 20 times; means and standard deviations are reported.
* `src/kan_repro_*.py`, `src/recovery_kan.py` and `src/extrapolation.py` monkey-patch a crash in
  pykan 0.2.8 (`curve2coef`). See PITFALL-1 in `docs/REPRODUCTION.md`.

## Citing

If you use this code, please cite the original work as well as this repository. A BibTeX entry
for the manuscript in `paper/` will be added on publication.

## License

MIT, see `LICENSE`. The datasets belong to their original authors and are not redistributed here.
