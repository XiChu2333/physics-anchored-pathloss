"""
Physics-anchored discovery on measured data.
Rather than searching for the whole expression, the non-negotiable part of the model is

fixed and only the correction term is searched for:

    PL = [ PL0 + 10 n log10(d) ]  +  g(environment variables [, d])
         \______ backbone _____/     \____ discovered ____/

The backbone is fitted by constrained least squares (n >= 0, hence monotone in d) and
the correction is found by PySR on the residual. Variants:
  strict  : g uses environment variables only (outdoor hed; indoor nw, nf), so
            monotonicity in d holds by construction
  flexible: g may also use d (allowing a dual-slope form); monotonicity is checked
Baselines: KAN auto-symbolic, KAN spline, and the published empirical models.

Note: frequency varies by only 0.05% in both measured sets (868.1-868.5 MHz), so the
data carry no frequency information. The free-space term is constant here and is
absorbed into PL0; f is not offered as a discoverable variable. Deciding which variable
not to learn is exactly what the physical prior is for.

Usage: python anchored.py --dataset outdoor --variant strict --seed 0 --out x.json
"""
import argparse, os, json, re, time, warnings

from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import nnls

warnings.filterwarnings('ignore')

# Path to a clone of https://github.com/sensorlab/autopl (contains the .xlsx data files).
REPO = os.environ.get('AUTOPL_DATA', str(Path(__file__).resolve().parents[1] / 'data' / 'autopl'))
CFG = {
    'outdoor': dict(sheet='Outdoor', env=['hed'], all_feats=['hed', 'd', 'f']),
    'indoor':  dict(sheet='Indoor',  env=['nw', 'nf'], all_feats=['nw', 'nf', 'd', 'f']),
}
N_MC = 2000


def load(ds):
    c = CFG[ds]
    df = pd.read_excel(f'{REPO}/csv_experiments.xlsx', sheet_name=c['sheet'])
    df.columns = df.columns.str.strip()
    X = df[c['all_feats']].apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(df['PL'], errors='coerce')
    m = X.notna().all(1) & y.notna()
    X, y = X[m].reset_index(drop=True), y[m].values.astype(float)
    # same split convention as kan_repro_multi.py
    idx = np.arange(len(y))
    itr, ite = train_test_split(idx, test_size=0.2, random_state=42)
    return X, y, itr, ite


def fit_backbone(d, y):
    """PL = PL0 + b*log10(d) with b >= 0 (i.e. n >= 0), hence monotone in d."""
    A = np.column_stack([np.ones_like(d), np.log10(d)])
    # NNLS enforces b >= 0; PL0 may have either sign, so it is split into two parts
    A2 = np.column_stack([A[:, 0], -A[:, 0], A[:, 1]])
    coef, _ = nnls(A2, y)
    pl0 = coef[0] - coef[1]
    b = coef[2]
    return float(pl0), float(b)


def monotonic_d(expr, dsym, lo, hi, others):
    """Monotonicity rate in d for the assembled model."""
    if dsym is None or expr is None:
        return 1.0
    rng = np.random.default_rng(0)
    syms = sorted(expr.free_symbols, key=str)
    if not syms:
        return 1.0
    pts = []
    for s in syms:
        if s == dsym:
            pts.append(rng.uniform(lo, hi, N_MC))
        else:
            l, h = others.get(str(s), (0.0, 1.0))
            pts.append(rng.uniform(l, h, N_MC))
    try:
        fn = sp.lambdify(syms, sp.diff(expr, dsym), 'numpy')
        with np.errstate(all='ignore'):
            v = np.asarray(fn(*pts), dtype=complex) * np.ones(N_MC)
        ok = np.isfinite(v.real) & (np.abs(v.imag) < 1e-9)
        return float((v.real[ok] >= -1e-9).mean()) if ok.sum() else 0.0
    except Exception:
        return 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=list(CFG), required=True)
    p.add_argument('--variant', choices=['strict', 'flexible'], default='strict')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--iterations', type=int, default=40)
    p.add_argument('--maxsize', type=int, default=15)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    from pysr import PySRRegressor

    c = CFG[a.dataset]
    X, y, itr, ite = load(a.dataset)
    d_tr, d_te = X['d'].values[itr], X['d'].values[ite]
    y_tr, y_te = y[itr], y[ite]

    t0 = time.time()
    # ---- 1. Physical backbone (fitted on the training split only) ----
    pl0, b = fit_backbone(d_tr, y_tr)
    bb_tr = pl0 + b * np.log10(d_tr)
    bb_te = pl0 + b * np.log10(d_te)
    r_tr = y_tr - bb_tr

    rec = dict(dataset=a.dataset, variant=a.variant, seed=a.seed,
               PL0=round(pl0, 3), b=round(b, 3), n_exponent=round(b / 10, 3),
               r2_backbone_only=float(r2_score(y_te, bb_te)))

    # ---- 2. Discover the correction term on the residual ----
    gvars = list(c['env']) + (['d'] if a.variant == 'flexible' else [])
    Xg_tr = X[gvars].values[itr]
    Xg_te = X[gvars].values[ite]
    model = PySRRegressor(
        niterations=a.iterations,
        binary_operators=['+', '-', '*', '/'],
        unary_operators=['log', 'sqrt', 'square'],      # no trig: large-scale fading is not periodic
        maxsize=a.maxsize,
        populations=15,
        random_state=a.seed, deterministic=False, parallelism='serial',
        progress=False, verbosity=0, temp_equation_file=True,
    )
    model.fit(Xg_tr, r_tr)

    # ---- 2b. Validity-constrained selection over the Pareto front ----
    # PySR reports the most accurate expression by default. We walk the front from most
    dsym = sp.Symbol('d')
    d_lo, d_hi = float(X['d'].min()), float(X['d'].max())
    others = {v: (float(X[v].min()), float(X[v].max())) for v in gvars if v != 'd'}

    def to_named(e):
        ren = {s: sp.Symbol(gvars[int(re.fullmatch(r'x(\d+)', str(s)).group(1))])
               for s in e.free_symbols if re.fullmatch(r'x(\d+)', str(s))}
        return e.subs(ren)

    eqs = model.equations_
    order = eqs.sort_values('loss').index if eqs is not None else []
    chosen, chosen_i = None, None
    for i in order:
        try:
            g = to_named(model.sympy(i))
            full_i = sp.Float(pl0) + sp.Float(b) * sp.log(dsym, 10) + g
            if re.search(r'\b(sin|cos|tan)\b', str(g)):
                continue
            if monotonic_d(full_i, dsym, d_lo, d_hi, others) > 0.99:
                chosen, chosen_i = g, i
                break
        except Exception:
            continue
    if chosen is None:                      # no compliant candidate -> fall back to the default
        chosen, chosen_i = to_named(model.sympy()), None
    rec['pareto_selected_index'] = None if chosen_i is None else int(chosen_i)
    rec['pareto_size'] = int(len(eqs)) if eqs is not None else 0

    g_te = model.predict(Xg_te, index=chosen_i) if chosen_i is not None else model.predict(Xg_te)
    pred = bb_te + g_te

    rec.update(
        MAE=float(mean_absolute_error(y_te, pred)),
        MSE=float(mean_squared_error(y_te, pred)),
        MAPE=float(np.mean(np.abs((y_te - pred) / y_te)) * 100),
        R2=float(r2_score(y_te, pred)),
        time_s=round(time.time() - t0, 1),
    )

    # ---- 3. Assemble the full expression and run the physical checks ----
    try:
        gexpr = chosen
        full = sp.Float(pl0) + sp.Float(b) * sp.log(dsym, 10) + gexpr
        rec['formula'] = f"{pl0:.2f} + {b:.2f}*log10(d) + [{sp.nsimplify(gexpr, rational=False)}]"
        rec['g_expr'] = str(gexpr)
        rec['has_trig'] = bool(re.search(r'\b(sin|cos|tan)\b', str(gexpr)))
        rec['n_nodes'] = sum(1 for _ in sp.preorder_traversal(full))
        rec['mono_d'] = monotonic_d(full, dsym, d_lo, d_hi, others)
        rec['contains_d'] = True          # guaranteed by the backbone
        rec['valid'] = bool((not rec['has_trig']) and rec['mono_d'] > 0.99)
    except Exception as e:
        rec['error'] = repr(e); rec['valid'] = False

    json.dump(rec, open(a.out, 'w'), ensure_ascii=False, indent=2, default=float)
    print(f"[{a.dataset}/{a.variant} s{a.seed}] R2={rec.get('R2', float('nan')):.3f} "
          f"MAE={rec.get('MAE', float('nan')):.2f} valid={rec.get('valid')} "
          f"mono_d={rec.get('mono_d')} n={rec.get('n_exponent')} t={rec['time_s']}s")


if __name__ == '__main__':
    main()
