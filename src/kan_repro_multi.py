"""
Reproduction of AutoPL: KAN on abg / indoor / outdoor (TMC Tables V, VII, VIII).
Data handling follows the corresponding notebooks exactly:
  abg     : Propagation_models.xlsx sheet 'ABG'; min-max scaling from the interval given
            in the first row; 6 features; 80/20 then 80/20, with the validation subset
            used as the test set (as in the notebook); KAN [6,6,1] grid=10 steps=100 lamb=0.002
  indoor  : csv_experiments.xlsx sheet 'Indoor'; features [nw,nf,d,f]; no scaling; 80/20 (rs=42);
            KAN [4,1] g5 s100 λ0.0002
  outdoor : csv_experiments.xlsx sheet 'Outdoor'; features [hed,d,f]; no scaling; 80/20 (rs=42);
            KAN [3,1] g50 s100 λ0.02
Usage: python kan_repro_multi.py --dataset abg --seed 42 --out r.json
"""
import argparse, os, json, re, time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             mean_absolute_percentage_error, r2_score)
from kan import KAN, add_symbolic
from kan.utils import ex_round

# ---- PITFALL-1: pykan 0.2.8 curve2coef crash patch (same as kan_repro_ci.py) ----
import kan.spline as _spl
import kan.KANLayer as _kl
import kan.MultKAN as _mk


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


_spl.curve2coef = _safe_curve2coef
_kl.curve2coef = _safe_curve2coef
_mk.curve2coef = _safe_curve2coef

# Path to a clone of https://github.com/sensorlab/autopl (contains the .xlsx data files).
REPO = os.environ.get('AUTOPL_DATA', str(Path(__file__).resolve().parents[1] / 'data' / 'autopl'))

CFG = {
    'abg':     dict(width=[6, 6, 1], grid=10, steps=100, lamb=0.002),
    'indoor':  dict(width=[4, 1],    grid=5,  steps=100, lamb=0.0002),
    'outdoor': dict(width=[3, 1],    grid=50, steps=100, lamb=0.02),
}


def _interval(v):
    m = re.match(r'\[([0-9.eE+-]+),\s*([0-9.eE+-]+)\]', str(v))
    return float(m.group(1)), float(m.group(2))


def load_abg():
    df = pd.read_excel(f'{REPO}/Propagation_models.xlsx', sheet_name='ABG', header=0)
    first = df.iloc[0]
    df = df.drop(index=0)
    df.columns = df.columns.str.strip()
    cols = ['alpha', 'gamma', 'beta', 'f', 'd', 'X']
    for c in cols:
        lo, hi = _interval(first[c])
        df[c] = (pd.to_numeric(df[c], errors='coerce') - lo) / (hi - lo)
    df = df.dropna()
    X = df[cols].values.astype(np.float32)
    y = pd.to_numeric(df['PL_ABG'], errors='coerce').values.astype(np.float32)
    # notebook: 80/20, then 80/20 again, with the validation subset used as test
    Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    Xtr, Xval, ytr, yval = train_test_split(Xtv, ytv, test_size=0.2, random_state=42)
    return Xtr, Xval, ytr, yval


def load_sheet(sheet, feats):
    df = pd.read_excel(f'{REPO}/csv_experiments.xlsx', sheet_name=sheet, header=0)
    df.columns = df.columns.str.strip()
    X = df[feats].values.astype(np.float32)
    y = df['PL'].values.astype(np.float32)
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_data(name):
    if name == 'abg':
        Xtr, Xte, ytr, yte = load_abg()
    elif name == 'indoor':
        Xtr, Xte, ytr, yte = load_sheet('Indoor', ['nw', 'nf', 'd', 'f'])
    else:
        Xtr, Xte, ytr, yte = load_sheet('Outdoor', ['hed', 'd', 'f'])
    return {
        'train_input': torch.tensor(Xtr, dtype=torch.float32),
        'test_input': torch.tensor(Xte, dtype=torch.float32),
        'train_label': torch.tensor(ytr, dtype=torch.float32).unsqueeze(1),
        'test_label': torch.tensor(yte, dtype=torch.float32).unsqueeze(1),
    }


def metrics(model, ds):
    with torch.no_grad():
        yp = model(ds['test_input']).cpu().numpy().ravel()
    yt = ds['test_label'].cpu().numpy().ravel()
    if np.isnan(yp).any():
        return {'MAE': None, 'MSE': None, 'MAPE': None, 'R2': None, 'nan_pred': True}
    return dict(MAE=float(mean_absolute_error(yt, yp)),
                MSE=float(mean_squared_error(yt, yp)),
                MAPE=float(mean_absolute_percentage_error(yt, yp) * 100),
                R2=float(r2_score(yt, yp)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=list(CFG), required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=str, required=True)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = CFG[a.dataset]
    ds = get_data(a.dataset)

    res = {'dataset': a.dataset, 'seed': a.seed, 'cfg': cfg,
           'n_train': int(ds['train_input'].shape[0]),
           'n_test': int(ds['test_input'].shape[0])}
    t0 = time.time()
    model = KAN(width=cfg['width'], grid=cfg['grid'], k=3, seed=a.seed, device='cpu')
    model.fit(ds, opt='LBFGS', steps=cfg['steps'], lamb=cfg['lamb'], lamb_entropy=2.)
    res['kan'] = metrics(model, ds)
    try:
        add_symbolic('log10', torch.log10)
    except Exception:
        pass
    try:
        model.auto_symbolic()
        res['kan_symbolic'] = metrics(model, ds)
        formula = str(ex_round(model.symbolic_formula()[0][0], 3))
        res['formula'] = formula
        res['has_trig'] = bool(re.search(r'\b(sin|cos|tan)\b', formula))
    except Exception as e:
        res['symbolic_error'] = repr(e)
    res['time_s'] = round(time.time() - t0, 1)

    with open(a.out, 'w') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    k, s = res.get('kan', {}), res.get('kan_symbolic', {})
    print(f"[{a.dataset} seed{a.seed}] spline R2={k.get('R2')} | symbolic R2={s.get('R2')} | trig={res.get('has_trig')}")


if __name__ == '__main__':
    main()
