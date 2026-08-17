"""
Structural stability: three settings compared.
  M0 baseline : a single run, which returns a different structure almost every time
  M1 consensus: run R times, vote by canonical structural signature, and keep the
                best-fitting member of the majority structure
  M2 templates: enumerate physically meaningful correction forms and select by
                cross-validation; deterministic given the data

canonical_signature() normalises an expression into a multiset of additive terms with
numeric factors stripped, so `0.113 - 0.084/(hed-1.19)` and `0.112 - 0.081/(hed-1.20)`
count as the same structure.

Usage:
  python stability.py --mode templates                 # M2, deterministic, seconds
  python stability.py --mode consensus --dataset indoor
"""
import argparse, os, glob, json, re
from collections import Counter

from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.optimize import nnls, least_squares

# Path to a clone of https://github.com/sensorlab/autopl (contains the .xlsx data files).
REPO = os.environ.get('AUTOPL_DATA', str(Path(__file__).resolve().parents[1] / 'data' / 'autopl'))
CFG = {
    'outdoor': dict(sheet='Outdoor', env=['hed'], all_feats=['hed', 'd', 'f']),
    'indoor':  dict(sheet='Indoor',  env=['nw', 'nf'], all_feats=['nw', 'nf', 'd', 'f']),
}


# ---------------------------------------------------------- canonical structural signature
def _strip_coeff(term):
    """Strip numeric factors from a term, keeping its structure; a numeric term -> 'const'."""
    if term.is_Number:
        return 'const'
    if term.is_Mul:
        keep = [f for f in term.args if not f.is_Number]
        term = sp.Mul(*keep) if keep else sp.Integer(1)
    return _canon_atom(term)


def _canon_atom(e):
    """Replace numeric constants with a placeholder C to obtain the structural form."""
    C = sp.Symbol('C')
    e = e.replace(lambda x: x.is_Number and not x.is_Integer, lambda x: C)
    e = e.replace(lambda x: x.is_Integer and abs(x) > 1, lambda x: C)
    return sp.srepr(sp.simplify(e)) if len(str(e)) < 200 else str(e)


def canonical_signature(expr):
    """Structural signature: the sorted multiset of canonicalised additive terms."""
    try:
        e = sp.expand(expr)
    except Exception:
        e = expr
    terms = e.args if e.is_Add else (e,)
    sig = sorted({_strip_coeff(t) for t in terms})
    return ' | '.join(sig)


def short_sig(expr):
    """Readable short signature: variables and operator types of each additive term."""
    try:
        e = sp.expand(expr)
    except Exception:
        e = expr
    terms = e.args if e.is_Add else (e,)
    out = []
    for t in terms:
        if t.is_Number:
            out.append('c'); continue
        vs = ''.join(sorted(str(s) for s in t.free_symbols))
        ops = set()
        for nd in sp.preorder_traversal(t):
            if isinstance(nd, sp.log): ops.add('log')
            elif isinstance(nd, (sp.sin, sp.cos, sp.tan)): ops.add('trig')
            elif isinstance(nd, sp.Pow):
                ops.add('inv' if (nd.exp.is_Number and nd.exp < 0) else 'pow')
        out.append(f"{vs}[{','.join(sorted(ops)) or 'lin'}]")
    return '+'.join(sorted(out))


# ---------------------------------------------------------------- data and backbone
def load(ds):
    c = CFG[ds]
    df = pd.read_excel(f'{REPO}/csv_experiments.xlsx', sheet_name=c['sheet'])
    df.columns = df.columns.str.strip()
    X = df[c['all_feats']].apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(df['PL'], errors='coerce')
    m = X.notna().all(1) & y.notna()
    X, y = X[m].reset_index(drop=True), y[m].values.astype(float)
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
    return X, y, itr, ite


def fit_backbone(d, y):
    A2 = np.column_stack([np.ones_like(d), -np.ones_like(d), np.log10(d)])
    coef, _ = nnls(A2, y)
    return float(coef[0] - coef[1]), float(coef[2])


# ---------------------------------------------------------------- M2 template library
# Each template: (name, number of parameters, f(params, X) -> correction), X a DataFrame
TEMPLATES = {
    'indoor': [
        ('zero',              0, lambda p, X: np.zeros(len(X))),
        ('a*nw',              1, lambda p, X: p[0] * X['nw'].values),
        ('a*nf',              1, lambda p, X: p[0] * X['nf'].values),
        ('a*nw + b*nf',       2, lambda p, X: p[0] * X['nw'].values + p[1] * X['nf'].values),
        ('a*nw + b*log(1+nf)', 2, lambda p, X: p[0] * X['nw'].values + p[1] * np.log10(1 + X['nf'].values)),
        ('a*log(1+nw) + b*log(1+nf)', 2,
         lambda p, X: p[0] * np.log10(1 + X['nw'].values) + p[1] * np.log10(1 + X['nf'].values)),
        ('a*nw + b*nf + c*nw*nf', 3,
         lambda p, X: p[0] * X['nw'].values + p[1] * X['nf'].values + p[2] * X['nw'].values * X['nf'].values),
        ('MWF: a*nw + b*nf^((nf+2)/(nf+1)-c)', 3,
         lambda p, X: p[0] * X['nw'].values + p[1] * X['nf'].values ** (
             (X['nf'].values + 2) / (X['nf'].values + 1) - p[2])),
    ],
    'outdoor': [
        ('zero',                 0, lambda p, X: np.zeros(len(X))),
        ('a*log10(hed)',         1, lambda p, X: p[0] * np.log10(X['hed'].values)),
        ('a*hed',                1, lambda p, X: p[0] * X['hed'].values),
        ('a*log10(hed) + b*hed', 2, lambda p, X: p[0] * np.log10(X['hed'].values) + p[1] * X['hed'].values),
        ('a/hed',                1, lambda p, X: p[0] / X['hed'].values),
        ('a*sqrt(hed)',          1, lambda p, X: p[0] * np.sqrt(X['hed'].values)),
    ],
}


def fit_template(tpl, X, r):
    """Fit the template parameters by least squares."""
    name, k, fn = tpl
    if k == 0:
        return np.array([]), float(np.mean((r - fn([], X)) ** 2))

    def res(p):
        with np.errstate(all='ignore'):
            v = fn(p, X)
        return np.nan_to_num(v - r, nan=1e6, posinf=1e6, neginf=-1e6)

    best = None
    for x0 in ([np.zeros(k)] + [np.ones(k) * s for s in (0.5, -0.5, 2.0)]):
        try:
            s = least_squares(res, x0, max_nfev=2000)
            if best is None or s.cost < best.cost:
                best = s
        except Exception:
            continue
    if best is None:
        return np.zeros(k), np.inf
    return best.x, float(np.mean(best.fun ** 2))


def m2_templates(ds, n_splits=5):
    """Template selection by cross-validation (deterministic given the data)."""
    X, y, itr, ite = load(ds)
    d = X['d'].values
    pl0, b = fit_backbone(d[itr], y[itr])
    r_tr = y[itr] - (pl0 + b * np.log10(d[itr]))
    Xtr = X.iloc[itr].reset_index(drop=True)

    rows = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tpl in TEMPLATES[ds]:
        cv = []
        for a, bidx in kf.split(Xtr):
            p, _ = fit_template(tpl, Xtr.iloc[a].reset_index(drop=True), r_tr[a])
            with np.errstate(all='ignore'):
                pred = tpl[2](p, Xtr.iloc[bidx].reset_index(drop=True))
            cv.append(np.mean(np.nan_to_num(pred - r_tr[bidx], nan=1e6) ** 2))
        rows.append((tpl[0], float(np.mean(cv))))
    rows.sort(key=lambda t: t[1])
    best_name = rows[0][0]
    tpl = [t for t in TEMPLATES[ds] if t[0] == best_name][0]
    p, _ = fit_template(tpl, Xtr, r_tr)
    with np.errstate(all='ignore'):
        pred = pl0 + b * np.log10(d[ite]) + tpl[2](p, X.iloc[ite].reset_index(drop=True))
    return dict(dataset=ds, method='M2_templates', structure=best_name,
                params=[round(float(v), 4) for v in p], PL0=round(pl0, 2), b=round(b, 2),
                n_exponent=round(b / 10, 3),
                R2=float(r2_score(y[ite], pred)), MAE=float(mean_absolute_error(y[ite], pred)),
                cv_ranking=[(n, round(c, 3)) for n, c in rows])


# ---------------------------------------------------------------- M0 / M1 analysis
def analyse_runs(ds, variant='strict', pattern=None):
    files = sorted(glob.glob(pattern or f'anch/{ds}_{variant}_s*.json'))
    recs = []
    for f in files:
        r = json.load(open(f))
        if not r.get('g_expr'):
            continue
        try:
            e = sp.sympify(r['g_expr'])
            recs.append(dict(seed=r['seed'], R2=r['R2'], MAE=r['MAE'],
                             sig=canonical_signature(e), short=short_sig(e), expr=r['g_expr']))
        except Exception:
            continue
    return recs


def consensus(recs, batch):
    """M1: vote by signature within a batch and keep the best-fitting member."""
    sub = [r for r in recs if r['seed'] in batch]
    if not sub:
        return None
    cnt = Counter(r['short'] for r in sub)
    top, votes = cnt.most_common(1)[0]
    cand = [r for r in sub if r['short'] == top]
    best = max(cand, key=lambda r: r['R2'])
    return dict(structure=top, votes=votes, n=len(sub), R2=best['R2'], MAE=best['MAE'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['templates', 'signature', 'consensus'], default='templates')
    p.add_argument('--dataset', default=None)
    p.add_argument('--batch-size', type=int, default=5)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    dss = [a.dataset] if a.dataset else ['indoor', 'outdoor']
    out = {}

    if a.mode == 'templates':
        for ds in dss:
            r = m2_templates(ds)
            out[ds] = r
            print(f"[M2 {ds}] selected: {r['structure']}  params={r['params']}  "
                  f"R2={r['R2']:.3f} MAE={r['MAE']:.2f}  (n={r['n_exponent']}, PL0={r['PL0']})")
            for n, c in r['cv_ranking']:
                print(f"      CV {c:>10.3f}  {n}")

    elif a.mode == 'signature':
        for ds in dss:
            for v in ['strict', 'flexible']:
                recs = analyse_runs(ds, v)
                if not recs:
                    continue
                c_can = Counter(r['sig'] for r in recs)
                c_sht = Counter(r['short'] for r in recs)
                print(f"[{ds}/{v}] n={len(recs)}  canonical signatures={len(c_can)}  short={len(c_sht)}")
                for s, k in c_sht.most_common():
                    print(f"      {k:>2}x  {s}")
                out[f'{ds}_{v}'] = dict(n=len(recs), k_canonical=len(c_can), k_short=len(c_sht),
                                        dist=dict(c_sht))

    else:   # consensus
        for ds in dss:
            recs = analyse_runs(ds, 'strict', pattern=f'anch_ms/{ds}_s*.json')
            if not recs:
                recs = analyse_runs(ds, 'strict')
            seeds = sorted(r['seed'] for r in recs)
            B = a.batch_size
            trials = [seeds[i:i + B] for i in range(0, len(seeds) - B + 1, B)]
            res = [consensus(recs, set(t)) for t in trials]
            res = [r for r in res if r]
            k_single = len(Counter(r['short'] for r in recs))
            k_cons = len(Counter(r['structure'] for r in res))
            print(f"[M1 {ds}] structures from single runs={k_single}/{len(recs)}  |  "
                  f"after consensus ({B} runs per batch)={k_cons} over {len(res)} batches")
            for r in res:
                print(f"      {r['votes']}/{r['n']} votes  R2={r['R2']:.3f}  {r['structure']}")
            out[ds] = dict(k_single=k_single, n_runs=len(recs), k_consensus=k_cons,
                           n_trials=len(res), trials=res)

    if a.out:
        json.dump(out, open(a.out, 'w'), ensure_ascii=False, indent=2, default=str)


if __name__ == '__main__':
    main()
