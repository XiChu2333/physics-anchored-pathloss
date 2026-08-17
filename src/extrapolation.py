"""
D4: extrapolation reliability.
Tests the common but unverified claim that closed-form models extrapolate predictably.

Splits are made on distance rather than at random:
  interp     : random 80/20 (interpolation baseline)
  extrap_far : train on the near 80%, test on the far 20%
  extrap_near: train on the far 80%, test on the near 20%

Methods compared:
  classical  : PL0 + b*log10(d)            (classical, monotone)
  anchored   : backbone + template selection (this work; monotone by construction)
  kan_spline : KAN spline               (black box, no closed form)
  kan_symbol : KAN auto-symbolic        (free-form expression)
  gbm        : gradient boosting        (black-box baseline)

Usage: python extrapolation.py --dataset indoor --split extrap_far --seed 0
"""
import argparse, os, json, re, warnings

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import sympy as sp
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import HistGradientBoostingRegressor as GBM
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.optimize import lsq_linear

warnings.filterwarnings('ignore')

from kan import KAN, add_symbolic
from kan.utils import ex_round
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

# Path to a clone of https://github.com/sensorlab/autopl (contains the .xlsx data files).
REPO = os.environ.get('AUTOPL_DATA', str(Path(__file__).resolve().parents[1] / 'data' / 'autopl'))
CFG = {
    'indoor':  dict(sheet='Indoor',  feats=['nw', 'nf', 'd', 'f'], env=['nw', 'nf'],
                    width=[4, 1], grid=5, lamb=0.0002),
    'outdoor': dict(sheet='Outdoor', feats=['hed', 'd', 'f'], env=['hed'],
                    width=[3, 1], grid=50, lamb=0.02),
}

TPL = {
    'indoor': [('zero', lambda c: None),
               ('a*nw', lambda c: c[['nw']].values),
               ('a*nf', lambda c: c[['nf']].values),
               ('a*nw+b*nf', lambda c: c[['nw', 'nf']].values),
               ('a*nw+b*nf+c*nw*nf',
                lambda c: np.column_stack([c['nw'], c['nf'], c['nw'] * c['nf']]))],
    'outdoor': [('zero', lambda c: None),
                ('a*log10(hed)', lambda c: np.log10(c[['hed']].values)),
                ('a*hed', lambda c: c[['hed']].values),
                ('a*log10(hed)+b*hed',
                 lambda c: np.column_stack([np.log10(c['hed']), c['hed']]))],
}


def load(ds):
    c = CFG[ds]
    df = pd.read_excel(f'{REPO}/csv_experiments.xlsx', sheet_name=c['sheet'])
    df.columns = df.columns.str.strip()
    X = df[c['feats']].apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(df['PL'], errors='coerce')
    m = X.notna().all(axis=1) & y.notna()
    return X[m].reset_index(drop=True), y[m].values.astype(float)


def split(X, y, how, seed):
    d = X['d'].values
    n = len(y)
    if how == 'interp':
        return train_test_split(np.arange(n), test_size=0.2, random_state=seed)
    order = np.argsort(d)
    k = int(0.8 * n)
    if how == 'extrap_far':          # train near -> test far
        return order[:k], order[k:]
    return order[n - k:], order[:n - k]   # train far -> test near


def design(ds, name, fn, Xs):
    one = np.ones((len(Xs), 1))
    if name == 'zero':
        return one
    return np.column_stack([one, fn(Xs)])


def anchored_fit(ds, X, y, itr):
    d = X['d'].values
    A = np.column_stack([np.ones(len(d)), np.log10(d)])
    bb = lsq_linear(A[itr], y[itr], bounds=([-np.inf, 0.0], [np.inf, np.inf])).x
    r = y[itr] - A[itr] @ bb
    Xtr = X.iloc[itr].reset_index(drop=True)
    kf = KFold(5, shuffle=True, random_state=0)
    best, bestcv = None, np.inf
    for name, fn in TPL[ds]:
        cv = []
        for a, b in kf.split(Xtr):
            D = design(ds, name, fn, Xtr.iloc[a].reset_index(drop=True))
            co, *_ = np.linalg.lstsq(D, r[a], rcond=None)
            Db = design(ds, name, fn, Xtr.iloc[b].reset_index(drop=True))
            cv.append(np.mean((Db @ co - r[b]) ** 2))
        m = float(np.mean(cv))
        if m < bestcv:
            best, bestcv = (name, fn), m
    name, fn = best
    # joint refit
    D = design(ds, name, fn, Xtr)
    J = np.column_stack([A[itr], D[:, 1:]]) if D.shape[1] > 1 else A[itr]
    lo = np.full(J.shape[1], -np.inf); lo[1] = 0.0
    th = lsq_linear(J, y[itr], bounds=(lo, np.full(J.shape[1], np.inf))).x

    def predict(idx):
        Xi = X.iloc[idx].reset_index(drop=True)
        Di = design(ds, name, fn, Xi)
        Ji = np.column_stack([A[idx], Di[:, 1:]]) if Di.shape[1] > 1 else A[idx]
        return Ji @ th
    return predict, name


def kan_fit(ds, X, y, itr, ite, seed):
    c = CFG[ds]
    dsx = {'train_input': torch.tensor(X.values[itr], dtype=torch.float32),
           'test_input': torch.tensor(X.values[ite], dtype=torch.float32),
           'train_label': torch.tensor(y[itr], dtype=torch.float32).unsqueeze(1),
           'test_label': torch.tensor(y[ite], dtype=torch.float32).unsqueeze(1)}
    torch.manual_seed(seed)
    m = KAN(width=c['width'], grid=c['grid'], k=3, seed=seed, device='cpu')
    m.fit(dsx, opt='LBFGS', steps=100, lamb=c['lamb'], lamb_entropy=2.)
    with torch.no_grad():
        p_spline = m(dsx['test_input']).numpy().ravel()
    try:
        add_symbolic('log10', torch.log10)
    except Exception:
        pass
    try:
        m.auto_symbolic()
        with torch.no_grad():
            p_sym = m(dsx['test_input']).numpy().ravel()
    except Exception:
        p_sym = np.full(len(ite), np.nan)
    return p_spline, p_sym


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=list(CFG), required=True)
    p.add_argument('--split', choices=['interp', 'extrap_far', 'extrap_near'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    X, y = load(a.dataset)
    itr, ite = split(X, y, a.split, a.seed)
    d = X['d'].values
    rec = dict(dataset=a.dataset, split=a.split, seed=a.seed,
               n_train=len(itr), n_test=len(ite),
               train_d=[float(d[itr].min()), float(d[itr].max())],
               test_d=[float(d[ite].min()), float(d[ite].max())], methods={})

    def add(name, pred):
        pred = np.asarray(pred, dtype=float)
        ok = np.isfinite(pred)
        rec['methods'][name] = dict(
            MAE=float(mean_absolute_error(y[ite][ok], pred[ok])) if ok.any() else None,
            R2=float(r2_score(y[ite][ok], pred[ok])) if ok.sum() > 1 else None,
            n_finite=int(ok.sum()))

    # classical
    A = np.column_stack([np.ones(len(d)), np.log10(d)])
    co = lsq_linear(A[itr], y[itr], bounds=([-np.inf, 0.0], [np.inf, np.inf])).x
    add('classical', A[ite] @ co)
    # anchored
    pf, tname = anchored_fit(a.dataset, X, y, itr)
    add('anchored', pf(ite))
    rec['anchored_template'] = tname
    # gbm
    add('gbm', GBM(random_state=seed if (seed := a.seed) else 0).fit(X.values[itr], y[itr]).predict(X.values[ite]))
    # kan
    ps, py = kan_fit(a.dataset, X, y, itr, ite, a.seed)
    add('kan_spline', ps)
    add('kan_symbolic', py)

    json.dump(rec, open(a.out, 'w'), ensure_ascii=False, indent=2)
    s = ' | '.join(f"{k}:{v['MAE']:.2f}" if v['MAE'] is not None else f'{k}:nan'
                   for k, v in rec['methods'].items())
    print(f"[{a.dataset}/{a.split} s{a.seed}] train_d={rec['train_d'][0]:.0f}-{rec['train_d'][1]:.0f} "
          f"test_d={rec['test_d'][0]:.0f}-{rec['test_d'][1]:.0f} | MAE  {s}")


if __name__ == '__main__':
    main()
