# Physics-Anchored Discovery of Trustworthy Pathloss Models

Official code for the paper *Physics-Anchored Discovery of Trustworthy Pathloss Models*
(`paper/main.pdf`).

Automated model discovery can return a pathloss formula that fits well and cannot be used: it may
decrease with distance, oscillate with frequency, or omit distance entirely. This repository
contains **the proposed method**, which produces models that cannot do any of those things, and
**the evaluation tools** used to show why that matters. Reproduction of the prior work we build on
is included as the baseline.

## The method

```
PL = [ c0 + c1·log10(f) + c2·log10(d) ]  +  g(environment variables)
     \____________ backbone ___________/     \____ discovered ____/
```

Three components:

1. **Anchoring** (`src/anchored.py`) — the part of the model physics already determines is fixed
   and fitted under `c1, c2 ≥ 0`. The result cannot omit distance and cannot decrease with it.
2. **Validity-constrained selection** — the symbolic regressor's Pareto front is walked from most
   to least accurate, and the first candidate that passes an explicit physical check is taken,
   instead of the most accurate one.
3. **Structure stabilisation** (`src/stability.py`) — either consensus over repeated runs, or
   cross-validated selection from a library of physically meaningful correction forms, which is
   deterministic given the data.

### What it achieves

| | Published KAN pipeline | This method |
|---|---|---|
| Physically valid expressions (measured data) | 0 / 40 runs | **40 / 40 runs** |
| Same structure across repeats | 2 distinct structures, all invalid | **1 structure, 30/30 bootstrap resamples** |
| True structure recovered (synthetic, known target) | 4 / 240 runs | **30 / 30 runs**, every noise level to σ=12 dB |
| Free-space constant recovered | — | **−147.55 dB** (true −147.55 dB) |
| Extrapolation degradation in distance | 1.55× | **1.08×** (gradient boosting: 6.11×) |
| Indoor test R² | 0.756 (invalid) | 0.720 (valid); monotone ceiling is 0.785 |

On the indoor set the method independently selects `a·n_w + b·n_f^((n_f+2)/(n_f+1)−c)`, the
multi-wall-and-floor form published for that environment, with a better fit than the published
parameters (MAE 7.12 against 7.64). On the outdoor set it selects the zero correction, which is
the right answer for data in which antenna height correlates with pathloss at −0.03.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-kan.txt -r requirements-pysr.txt
git clone https://github.com/sensorlab/autopl data/autopl     # measurement files
export AUTOPL_DATA=$PWD/data/autopl

# Run the proposed method on measured data
python src/anchored.py --dataset indoor --variant flexible --seed 0 --out out.json

# Deterministic variant (template selection, no random seed)
python src/stability.py --mode templates

# Closed-loop check on synthetic data with a known answer
python src/anchored_recovery.py --backbone simple --sigma 4 --seed 0

# The method end to end in ~30 lines
python examples/minimal_anchored.py
```

## Repository layout

**Proposed method**

| File | Purpose |
|---|---|
| `src/anchored.py` | Physics-anchored discovery with validity-constrained Pareto selection |
| `src/stability.py` | Canonical structural signatures; consensus (M1) and template selection (M2) |
| `src/stability_bootstrap.py` | Stability of template selection under data resampling |
| `src/anchored_recovery.py` | Closed-loop recovery test on synthetic data with a known target |

**Evaluation tools**

| File | Purpose |
|---|---|
| `src/scorecard.py` | Trustworthiness scorecard: physical validity, structural stability, complexity |
| `src/recovery_kan.py` | Ground-truth recovery sweep over noise and sample size (KAN) |
| `src/recovery_pysr.py` | The same protocol for PySR, with a `--no-trig` operator ablation |
| `src/extrapolation.py` | Extrapolation study, splitting on distance rather than at random |

The monotone ceiling (the accuracy any physically valid model can reach on a dataset, by isotonic
regression) is computed in `figures/plot_anchored.py` and `src/extrapolation.py`.

**Baseline reproduction**

| File | Purpose |
|---|---|
| `src/kan_repro_ci.py` | KAN on CI synthetic data (Table VI of the prior work) |
| `src/kan_repro_multi.py` | KAN on ABG, indoor and outdoor (Tables V, VII, VIII) |
| `scripts/run_dsr_ci.sh` | DSR reproduction, three training policies |

**Other**

`figures/` plot scripts and vector PDFs with their source data · `scripts/` batch drivers for the
full sweeps · `results/` raw JSON for all 551 runs · `paper/` manuscript sources ·
`docs/REPRODUCTION.md` protocol, deviations from the prior work, and 13 pitfalls.

## Why the evaluation tools are part of the contribution

Accuracy alone cannot tell you whether a discovered model is usable, so it also cannot tell you
whether a new method is better. Three findings from `src/scorecard.py` and `src/recovery_*.py`
motivate the method and are reported in the paper:

* On measured data, 40 of 40 runs of the published pipeline return a physically invalid
  expression. Indoor formulas reach R² = 0.756 while satisfying monotonicity in frequency on 10%
  of the input domain; the outdoor formula contains no distance term.
* On synthetic data with a known target, 240 runs recover the correct structure 4 times, and a
  twentyfold increase in training data leaves recovery at zero. PySR under the same protocol
  recovers 0 of 108, so this is not specific to one implementation.
* No monotone model can exceed R² = 0.198 on the outdoor dataset, while the published method
  reports 0.707 — that accuracy is not attainable within physics.

Removing trigonometric operators from the search library doubles the validity rate and leaves
recovery at zero, because the search escapes through squared terms instead. Constraining the
search space is not enough; the hypothesis space has to change.

## Installation notes

The KAN, PySR and DSR pipelines have incompatible dependencies. KAN and PySR coexist in one
environment; DSR needs its own:

```bash
python3.11 -m venv .venv-dso && source .venv-dso/bin/activate
pip install "numpy<1.24" "cython<3" openpyxl
git clone https://github.com/cfortuna/deep-symbolic-optimization
pip install -e deep-symbolic-optimization/dso
export DSO_HOME=$PWD/deep-symbolic-optimization
```

PySR fetches a Julia runtime on first import; if the download fails a checksum, install Julia 1.11
manually (see `docs/REPRODUCTION.md`, PITFALL-11). `src/kan_repro_*.py`, `src/recovery_kan.py` and
`src/extrapolation.py` monkey-patch a crash in pykan 0.2.8 (PITFALL-1).

Every configuration is run at least 20 times and reported as mean ± standard deviation. The full
study is roughly eight CPU-hours on two cores. All figures are vector PDF.

## Citing

```bibtex
@article{chu2026anchored,
  title  = {Physics-Anchored Discovery of Trustworthy Pathloss Models},
  author = {Chu, Xi and Guan, Ke},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/XiChu2333/physics-anchored-pathloss}
}
```

Please also cite the prior work this builds on:

```bibtex
@article{anaqreh2026automated,
  title   = {Automated Modeling Method for Pathloss Model Discovery},
  author  = {Anaqreh, Ahmad and Chou, Shih-Kai and Bertalani{\v{c}}, Bla{\v{z}} and
             Mohor{\v{c}}i{\v{c}}, Mihael and Lagkas, Thomas and Fortuna, Carolina},
  journal = {IEEE Transactions on Mobile Computing},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`. The datasets belong to their original authors and are not redistributed here.
