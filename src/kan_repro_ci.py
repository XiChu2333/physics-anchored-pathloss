"""
Reproduction of AutoPL: KAN on CI synthetic data (compare with TMC Table VI).
Pipeline (mirrors Fig. 2 of the paper and CIGeneric.ipynb):
  1. Generate 1000 synthetic samples from the CI formula (ranges as in Table I).
  2. Standardise the inputs (as the notebook does; the paper's footnote divides by the
     maximum instead - the discrepancy is documented in docs/REPRODUCTION.md).
  3. Train KAN [4,4,1], grid=8, k=3, steps=300, lamb=0.002 (Table III).
  4. Evaluate -> the 'KAN [4,4,1]' row of Table VI.
  5. Run auto_symbolic (spline-to-function mapping) and evaluate again -> the
     'KAN Auto-symbolic' row.  6. Print the discovered closed-form expression.

Usage: python kan_repro_ci.py --steps 300 --seed 42 [--refit-steps 100]
"""
import argparse, json, time, sys

import numpy as np
import torch
from scipy import constants
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             mean_absolute_percentage_error, r2_score)
from kan import KAN, create_dataset, add_symbolic
from kan.utils import ex_round

# ---- Patch: in pykan 0.2.8, curve2coef leaves `coef` undefined when lstsq fails, ----
# which raises UnboundLocalError. Trigger: after auto_symbolic, symbolic edges such as
# log10 produce NaN outside their domain and MKL SGELSY errors out. Fix: sanitise NaNs
# and fall back to a ridge pseudo-inverse. Listed as PITFALL-1 in docs/REPRODUCTION.md.
import kan.spline as _spl
import kan.KANLayer as _kl


def _safe_curve2coef(x_eval, y_eval, grid, k, lamb=1e-8):
    batch, in_dim = x_eval.shape[0], x_eval.shape[1]
    out_dim, n_coef = y_eval.shape[2], grid.shape[1] - k - 1
    x_eval = torch.nan_to_num(x_eval, nan=0.0, posinf=1e6, neginf=-1e6)
    y_eval = torch.nan_to_num(y_eval, nan=0.0, posinf=1e6, neginf=-1e6)
    mat = _spl.B_batch(x_eval, grid, k)
    mat = mat.permute(1, 0, 2)[:, None, :, :].expand(in_dim, out_dim, batch, n_coef)
    y = y_eval.permute(1, 2, 0).unsqueeze(dim=3)
    try:
        coef = torch.linalg.lstsq(mat, y, driver='gelsd').solution[:, :, :, 0]
        if torch.isnan(coef).any():
            raise RuntimeError('nan in lstsq solution')
    except Exception:
        XtX = mat.transpose(-2, -1) @ mat
        Xty = mat.transpose(-2, -1) @ y
        eye = torch.eye(n_coef, device=mat.device)[None, None]
        coef = (torch.linalg.pinv(XtX + lamb * eye) @ Xty)[:, :, :, 0]
    return coef


import kan.MultKAN as _mk
_spl.curve2coef = _safe_curve2coef
_kl.curve2coef = _safe_curve2coef  # KANLayer holds its own ref via `from .spline import *`
_mk.curve2coef = _safe_curve2coef  # MultKAN holds a ref via `from .spline import curve2coef`

p = argparse.ArgumentParser()
p.add_argument('--steps', type=int, default=300)
p.add_argument('--refit-steps', type=int, default=0)  # CIGeneric.ipynb performs no refit; 0 matches it
p.add_argument('--seed', type=int, default=42)
p.add_argument('--out', type=str, default='result.json')
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = 'cpu'

# ---- 1. Generate data from the CI formula (Eq. 2/3, ranges of Table I) ----
# PL_CI = 20 log10(4*pi*f/c) + 10*n*log10(d) + X
f_true = lambda x: (20 * torch.log10((4 * torch.pi * x[:, [0]]) / constants.c)
                    + 10 * x[:, [1]] * torch.log10(x[:, [2]]) + x[:, [3]])

dataset = create_dataset(
    f_true, n_var=4,
    ranges=[(2e9, 7.3e10), (2, 6), (1, 500), (4, 12)],  # f, n, d, X
    train_num=1000, device=device)

# ---- 2. Standardise inputs (fit on the training split only) ----
scaler = StandardScaler()
Xtr = scaler.fit_transform(dataset['train_input'].cpu().numpy())
Xte = scaler.transform(dataset['test_input'].cpu().numpy())
dataset['train_input'] = torch.tensor(Xtr, dtype=torch.float32)
dataset['test_input'] = torch.tensor(Xte, dtype=torch.float32)


def evaluate(model, tag):
    with torch.no_grad():
        y_pred = model(dataset['test_input']).cpu().numpy().ravel()
    y_true = dataset['test_label'].cpu().numpy().ravel()
    m = dict(
        MAE=float(mean_absolute_error(y_true, y_pred)),
        MSE=float(mean_squared_error(y_true, y_pred)),
        MAPE=float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        R2=float(r2_score(y_true, y_pred)))
    print(f"[{tag}] " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)
    return m


results = {'config': vars(args), 'pykan': '0.2.8'}

# ---- 3. Train KAN [4,4,1] (Table III: grid=8, k=3, steps=300, lamb=0.002) ----
t0 = time.time()
model = KAN(width=[4, 4, 1], grid=8, k=3, seed=args.seed, device=device)
model.fit(dataset, opt="LBFGS", steps=args.steps, lamb=0.002, lamb_entropy=2.)
results['train_time_s'] = round(time.time() - t0, 1)

# ---- 4. Spline-stage evaluation (Table VI: MAE 0.37+-0.22, R2 1.00+-0.00) ----
results['kan'] = evaluate(model, 'KAN spline')

# ---- 5. auto_symbolic (+ optional refit); Table VI: MAE 3.39+-2.12, R2 0.98+-0.02 ----
add_symbolic('log10', torch.log10)   # the notebook adds log10 to the candidate library
try:
    model.auto_symbolic()
    if args.refit_steps > 0:
        t0 = time.time()
        model.fit(dataset, opt="LBFGS", steps=args.refit_steps, lamb=0.002, lamb_entropy=2.)
        results['refit_time_s'] = round(time.time() - t0, 1)
    results['kan_symbolic'] = evaluate(model, 'KAN auto-symbolic')
    # ---- 6. Print the discovered expression ----
    formula = ex_round(model.symbolic_formula()[0][0], 3)
    results['formula'] = str(formula)
    print('\nDiscovered expression:\n', formula, flush=True)
except Exception as e:
    results['symbolic_error'] = repr(e)
    print('auto_symbolic stage failed:', repr(e), file=sys.stderr, flush=True)

with open(args.out, 'w') as fh:
    json.dump(results, fh, ensure_ascii=False, indent=2)
print('\nsaved ->', args.out)
