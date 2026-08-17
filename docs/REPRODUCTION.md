# Reproduction notes

Environment, protocol, deviations from the published work, and the pitfalls we hit. Everything
below was produced on two CPU cores; no GPU is required.

## Environments

| Line | Versions |
|---|---|
| KAN / anchored / analysis | Python 3.11, torch 2.13 (CPU), pykan 0.2.8, scikit-learn, sympy, pandas, openpyxl |
| PySR | PySR 1.5.10, Julia 1.11.9 |
| DSR | Python 3.11, TensorFlow 2.17.1, numpy 1.23.5, `cfortuna/deep-symbolic-optimization` |

The KAN and DSR lines cannot share an environment: the DSR fork pins `numpy<1.24`.

## Protocol

* Hyperparameters follow Table III of the original paper.
* Data handling follows the original notebooks exactly, including two conventions we would not
  have chosen ourselves (see deviations below).
* Every configuration is run at least 20 times. The original work reports 10. This matters: on
  the ABG dataset the share of invalid structures is 17% over 5 seeds and 57% over 21 seeds.
* Deterministic methods are assessed for stability over 30 bootstrap resamples of the training
  split rather than over seeds.

## Reproduction result

| Stage | Dataset | Published R² | This work R² |
|---|---|---|---|
| Spline | ABG | 0.99 ± 0.00 | 0.994 ± 0.015 |
| Spline | CI | 1.00 ± 0.00 | 0.999 ± 0.002 |
| Spline | Indoor | 0.77 ± 0.02 | 0.763 ± 0.001 |
| Spline | Outdoor | 0.57 ± 0.12 | 0.707 ± 0.002 |
| Auto-symbolic | ABG | 0.94 ± 0.04 | 0.935 ± 0.043 |
| Auto-symbolic | CI | 0.98 ± 0.02 | 0.734 ± 0.212 |
| Auto-symbolic | Indoor | 0.74 ± 0.02 | 0.756 ± 0.000 |
| Auto-symbolic | Outdoor | 0.15 ± 0.04 | −0.011 ± 0.001 |

The published numbers hold. The CI expression reproduces the published leading terms almost
coefficient by coefficient: we obtain `19.93·log10(5.09f + 9.20) + 43.76·log10(4.69d + 8.43)`
against a published `19.9·log10(5.2f + 9.3) + 43.8·log10(1.1d + 1.9)`.

DSR on CI: RSPG 0.76 ± 0.04 (published 0.72 ± 0.13), PQT 0.79 ± 0.06 (0.83 ± 0.07), VPG
0.71 ± 0.14 (0.68 ± 0.09). The policy ranking matches.

## Deviations we could not resolve

1. **Outdoor spline accuracy.** We obtain 0.707 ± 0.002 over 20 seeds against a published
   0.57 ± 0.12. The deviation exceeds one standard deviation. A plausible cause is a different
   run protocol (whether the data split is randomised across runs as well as the network
   initialisation).
2. **CI auto-symbolic variance.** We obtain 0.734 ± 0.212 against a published 0.98 ± 0.02. The
   published standard deviation implies that poor runs are very rare, which does not match what
   we observe.
3. **DSR expression compactness.** The published DSR-RSPG expression `23n + d/10 + log10(f) + 40`
   is compact and physically valid. Across 15 runs we obtained deeply nested expressions
   containing `cos` or `tan`. The published expression looks like a best-of-N selection.
4. **Flow diagram versus code.** Figure 2 of the paper states that edge weights are retrained
   after auto-symbolic mapping. The released notebooks do not do this, and retraining a
   symbolified model with the published regularisation diverges to NaN in our runs.
5. **Analytical baseline R² in Table VIII.** Outdoor pathloss has variance 118.9 in the released
   data. Table VIII reports MSE 1242.99 with R² 0.30 for the free-space baseline and MSE 398.88
   with R² 0.30 for the empirical model. Under `R² = 1 − MSE/Var` these give −9.45 and −2.35, and
   two MSE values differing by a factor of three cannot yield the same R². The indoor table is
   consistent with the standard definition. The outdoor analytical rows appear to use a different
   convention.

## Dataset properties worth knowing

* **Frequency has no variance.** Both measured datasets span 868.1–868.5 MHz, a single LoRaWAN
  channel: a range of 0.05%. Any frequency dependence discovered from these data is fitted noise.
* **Outdoor pathloss is not monotone in distance.** Spearman correlation between `d` and `PL` is
  0.392 outdoors against 0.855 indoors, and binned mean pathloss falls between 77 and 84 m and
  again between 160 and 170 m. The monotone ceiling is therefore 0.198 outdoors and 0.785 indoors.
* **Antenna height carries no signal outdoors.** Correlation with pathloss is −0.03. Cross-
  validated template selection correctly returns the zero correction.

## Pitfalls

| # | Problem | Resolution |
|---|---|---|
| 1 | pykan 0.2.8: `curve2coef` leaves `coef` undefined when `lstsq` fails (NaN input triggers an MKL SGELSY error), raising `UnboundLocalError` | Monkey-patch with NaN sanitisation and a ridge pseudo-inverse fallback. The patch must cover three references: `kan.spline`, `kan.KANLayer` and `kan.MultKAN` |
| 2 | Paper Figure 2 describes a refit step the code does not implement; performing it diverges | Skip by default, expose `--refit-steps` |
| 3 | No `requirements.txt` in the original repository | See `requirements-*.txt` here |
| 4 | The ABG notebook uses the validation subset as the test set; the true 20% hold-out is never evaluated | Kept as-is for faithfulness, documented here |
| 5 | Three different input scalings: the paper's footnote divides by the maximum, the CI notebook standardises, the measured notebooks do not scale | Follow the notebooks |
| 6 | Notebook cells are out of order and contain hard-coded results from earlier runs; they cannot be run top to bottom | Rewritten as deterministic scripts |
| 7 | The DSR fork pins `numpy<1.24`, conflicting with the KAN line | Separate virtual environments; `cython<3` is also required |
| 8 | `import dso` resolves to an empty namespace package unless run from the source directory | Set `PYTHONPATH=$DSO_HOME/dso` |
| 9 | `openpyxl` is missing from the DSR dependency list although the driver reads `.xlsx` | Install manually |
| 10 | DSR sample budgets differ by an order of magnitude between datasets (CI 1–3k, others 20–50k) | Validate the pipeline on CI first, run the rest overnight |
| 11 | PySR's automatic Julia download can fail a SHA-256 check on interrupted transfers | Download Julia 1.11.9 manually, extract to a fixed location, symlink onto `PATH` |
| 12 | Template libraries that duplicate a backbone term create collinearity, halving recovery | Keep the library linearly independent of the backbone (`usable_templates`) |
| 13 | At exactly zero noise, nested templates both achieve zero error and cross-validation cannot separate them | Only affects synthetic data at σ=0; report and move on |

## Run inventory

| Experiment | Runs |
|---|---|
| KAN reproduction (four datasets) | 82 |
| DSR reproduction (CI, three policies) | 15 |
| Recovery sweep, KAN | 108 |
| Recovery sweep, PySR | 108 |
| Operator-library ablation, PySR | 24 |
| Anchored discovery, measured | 40 |
| Anchored recovery, synthetic | 60 |
| Structural stability (meta-stability) | 96 |
| Extrapolation | 18 |
| **Total** | **551** |

(The manuscript quotes 503, which excludes the 48 runs superseded when the template library was
made linearly independent of the backbone; all records are kept here.)
