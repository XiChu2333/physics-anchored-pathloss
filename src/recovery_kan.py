"""
D3: ground-truth recovery rate.
Sweeps noise level and training-set size on CI synthetic data, where the target is
known, and measures how often KAN + auto_symbolic recovers the true structure.

Target: PL = 20*log10(4*pi*f/c) + 10*n*log10(d) + X  (+ Gaussian noise eps ~ N(0,sigma))
Graded criteria (variables x_1=f, x_2=n, x_3=d, x_4=X):
  L3 exact     : f and d each inside exactly one log, no trig, no nested log,
                 monotonicity rate in d and f above 0.99
  L2 valid     : no trig, both d and f present, monotonicity rate above 0.95
  L1 invalid   : everything else (trig term, missing variable, monotonicity violation)

Usage: python recovery_kan.py --sigma 4 --n-train 1000 --seed 0 --out x.json
"""
import argparse, json, re, time, warnings

import numpy as np
import torch
import sympy as sp
from scipy import constants
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from kan import KAN, add_symbolic
from kan.utils import ex_round

warnings.filterwarnings('ignore')

# ---- pykan 0.2.8 curve2coef crash patch (PITFALL-1) ----
import kan.spline as _spl, kan.KANLayer as _kl, kan.MultKAN as _mk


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
            raise RuntimeError
    except Exception:
        XtX = mat.transpose(-2, -1) @ mat
        Xty = mat.transpose(-2, -1) @ y
        eye = torch.eye(n_coef, device=mat.device)[None, None]
        coef = (torch.linalg.pinv(XtX + lamb * eye) @ Xty)[:, :, :, 0]
    return coef


_spl.curve2coef = _kl.curve2coef = _mk.curve2coef = _safe_curve2coef

DOM = (-1.8, 1.8)     # sampling domain after standardisation
N_MC = 1500


def make_data(n_train, sigma, seed):
    rng = np.random.default_rng(seed)
    n_total = int(n_train * 1.25)          # 80/20
    f = rng.uniform(2e9, 7.3e10, n_total)
    n = rng.uniform(2, 6, n_total)
    d = rng.uniform(1, 500, n_total)
    X = rng.uniform(4, 12, n_total)
    y = (20 * np.log10(4 * np.pi * f / constants.c) + 10 * n * np.log10(d) + X)
    if sigma > 0:
        y = y + rng.normal(0, sigma, n_total)
    Xin = np.stack([f, n, d, X], 1).astype(np.float32)
    cut = n_train
    sc = StandardScaler().fit(Xin[:cut])
    return {
        'train_input': torch.tensor(sc.transform(Xin[:cut]), dtype=torch.float32),
        'test_input': torch.tensor(sc.transform(Xin[cut:]), dtype=torch.float32),
        'train_label': torch.tensor(y[:cut], dtype=torch.float32).unsqueeze(1),
        'test_label': torch.tensor(y[cut:], dtype=torch.float32).unsqueeze(1),
    }


def analyse(formula):
    """Return (level, diagnostics)."""
    expr = sp.sympify(formula.replace('log10', 'LOG10'),
                      locals={'LOG10': lambda a: sp.log(a, 10)})
    syms = {str(s): s for s in expr.free_symbols}
    has_trig = bool(re.search(r'\b(sin|cos|tan)\b', formula))
    logs = [nd for nd in sp.preorder_traversal(expr) if isinstance(nd, sp.log)]
    nested = any(any(isinstance(m, sp.log) for m in sp.preorder_traversal(nd.args[0])) for nd in logs)
    # how many logarithms contain f (x_1) and d (x_3)
    cnt = {}
    for v in ('x_1', 'x_3'):
        s = syms.get(v)
        cnt[v] = sum(1 for nd in logs if s is not None and s in nd.free_symbols)
    # monotonicity
    rng = np.random.default_rng(0)
    order = sorted(expr.free_symbols, key=str)
    pts = [rng.uniform(*DOM, N_MC) for _ in order]
    mono = {}
    for v in ('x_1', 'x_3'):
        s = syms.get(v)
        if s is None:
            mono[v] = None
            continue
        fn = sp.lambdify(order, sp.diff(expr, s), 'numpy')
        with np.errstate(all='ignore'):
            val = np.asarray(fn(*pts), dtype=complex) * np.ones(N_MC)
        ok = np.isfinite(val.real) & (np.abs(val.imag) < 1e-9)
        mono[v] = float((val.real[ok] >= -1e-9).mean()) if ok.sum() else 0.0
    both = mono['x_1'] is not None and mono['x_3'] is not None
    mmin = min([m for m in mono.values() if m is not None], default=0.0)
    if (not has_trig) and (not nested) and both and cnt['x_1'] == 1 and cnt['x_3'] == 1 and mmin > 0.99:
        lvl = 3
    elif (not has_trig) and both and mmin > 0.95:
        lvl = 2
    else:
        lvl = 1
    return lvl, dict(has_trig=has_trig, nested=nested, n_log_f=cnt['x_1'], n_log_d=cnt['x_3'],
                     mono_f=mono['x_1'], mono_d=mono['x_3'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sigma', type=float, default=0.0)
    p.add_argument('--n-train', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ds = make_data(a.n_train, a.sigma, a.seed)
    t0 = time.time()
    model = KAN(width=[4, 4, 1], grid=8, k=3, seed=a.seed, device='cpu')
    model.fit(ds, opt='LBFGS', steps=a.steps, lamb=0.002, lamb_entropy=2.)
    with torch.no_grad():
        r2_spline = float(r2_score(ds['test_label'].numpy().ravel(),
                                   model(ds['test_input']).numpy().ravel()))
    rec = dict(sigma=a.sigma, n_train=a.n_train, seed=a.seed, r2_spline=r2_spline)
    try:
        add_symbolic('log10', torch.log10)
    except Exception:
        pass
    try:
        model.auto_symbolic()
        with torch.no_grad():
            rec['r2_symbolic'] = float(r2_score(ds['test_label'].numpy().ravel(),
                                                model(ds['test_input']).numpy().ravel()))
        formula = str(ex_round(model.symbolic_formula()[0][0], 3))
        rec['formula'] = formula
        lvl, diag = analyse(formula)
        rec['level'] = lvl
        rec.update(diag)
    except Exception as e:
        rec['error'] = repr(e)
        rec['level'] = 1
    rec['time_s'] = round(time.time() - t0, 1)
    json.dump(rec, open(a.out, 'w'), ensure_ascii=False, indent=2)
    print(f"[σ={a.sigma} n={a.n_train} s={a.seed}] L{rec.get('level')} "
          f"r2_spl={r2_spline:.3f} r2_sym={rec.get('r2_symbolic')} t={rec['time_s']}s")


if __name__ == '__main__':
    main()
