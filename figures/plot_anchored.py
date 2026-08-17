"""
Figure: physics-anchored discovery against baselines - accuracy and physical validity.
One panel per dataset. Markers show test R2; filled = physically valid, crossed = invalid.
Dashed lines mark the monotone ceiling (isotonic regression) and the black-box ceiling (GBM).
"""
import json, glob, os

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingRegressor as GBM
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Path to a clone of https://github.com/sensorlab/autopl (contains the .xlsx data files).
REPO = os.environ.get('AUTOPL_DATA', str(Path(__file__).resolve().parents[1] / 'data' / 'autopl'))
VALID, INVALID, INK, MUTED = '#2a78d6', '#e34948', '#0b0b0b', '#52514e'

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9a9a95', 'axes.linewidth': 0.8,
    'grid.color': '#e6e6e2', 'grid.linewidth': 0.6,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight',
})

SHEET = {'indoor': ('Indoor', ['nw', 'nf', 'd', 'f']), 'outdoor': ('Outdoor', ['hed', 'd', 'f'])}


def refs(ds):
    sh, feats = SHEET[ds]
    df = pd.read_excel(f'{REPO}/csv_experiments.xlsx', sheet_name=sh)
    df.columns = df.columns.str.strip()
    X = df[feats].apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(df['PL']).values
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
    d = X['d'].values
    iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(d[itr], y[itr])
    A = np.column_stack([np.ones(len(d)), np.log10(d)])
    co, *_ = np.linalg.lstsq(A[itr], y[itr], rcond=None)
    return dict(
        ceiling=r2_score(y[ite], iso.predict(d[ite])),
        gbm=r2_score(y[ite], GBM(random_state=0).fit(X.values[itr], y[itr]).predict(X.values[ite])),
        classical=r2_score(y[ite], A[ite] @ co))


def kan(ds, key):
    rs = [json.load(open(f)) for f in glob.glob(f'results/kan/{ds}_s*.json')]
    v = [r[key]['R2'] for r in rs if r.get(key) and r[key].get('R2') is not None]
    return float(np.mean(v)) if v else float('nan')


def anchored(ds, variant):
    rs = [json.load(open(f)) for f in glob.glob(f'results/anchored/{ds}_{variant}_s*.json')]
    if not rs:
        return float('nan'), 0.0, 0
    return (float(np.mean([r['R2'] for r in rs])),
            float(np.mean([bool(r.get('valid')) for r in rs])), len(rs))


fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharex=False)
for ax, ds, title in zip(axes, ['indoor', 'outdoor'], ['(a) Indoor (measured)', '(b) Outdoor (measured)']):
    R = refs(ds)
    a_s, v_s, n_s = anchored(ds, 'strict')
    a_f, v_f, n_f = anchored(ds, 'flexible')
    rows = [
        ('Classical log-distance\n(refit)', R['classical'], 1.0),
        ('KAN spline\n(not a formula)', kan(ds, 'kan'), np.nan),
        ('KAN auto-symbolic', kan(ds, 'kan_symbolic'), 0.0),
        (f'Anchored, strict\n(ours)', a_s, v_s),
        (f'Anchored, flexible\n+ valid-Pareto (ours)', a_f, v_f),
    ]
    ys = np.arange(len(rows))[::-1]
    for yy, (lab, r2, val) in zip(ys, rows):
        if np.isnan(val):
            col, face, mk = MUTED, 'white', 'o'
        elif val >= 0.99:
            col, face, mk = VALID, VALID, 'o'
        else:
            col, face, mk = INVALID, 'white', 'X'
        ax.plot([min(-0.1, r2 - 0.02), r2], [yy, yy], color='#d8d8d3', lw=1.2, zorder=1)
        ax.plot(r2, yy, marker=mk, ms=8, color=col, markerfacecolor=face,
                markeredgewidth=1.8, zorder=3, clip_on=False)
        ax.text(r2, yy + 0.26, f'{r2:.2f}', ha='center', fontsize=7, color=INK)
    ax.axvline(R['ceiling'], color='#1baf7a', ls='--', lw=1.3, zorder=2)
    ax.text(R['ceiling'], len(rows) - 0.45, ' monotone\n ceiling', color='#0f7a55',
            fontsize=6.8, va='top')
    ax.axvline(R['gbm'], color='#9a9a95', ls=':', lw=1.2, zorder=2)
    ax.text(R['gbm'], len(rows) - 1.35, ' black-box\n ceiling', color=MUTED,
            fontsize=6.8, va='top')
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    ax.set_xlabel(r'Test $R^2$')
    ax.set_xlim(-0.12, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.grid(axis='x', zorder=0); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=6)

h = [plt.Line2D([], [], marker='o', ls='', ms=7, color=VALID, markerfacecolor=VALID, label='physically valid'),
     plt.Line2D([], [], marker='X', ls='', ms=7, color=INVALID, markerfacecolor='white',
                markeredgewidth=1.8, label='physically invalid'),
     plt.Line2D([], [], marker='o', ls='', ms=7, color=MUTED, markerfacecolor='white', label='n/a (no closed form)')]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.10))
fig.tight_layout()
fig.savefig('figures/fig_anchored.pdf')     # vector output

with open('figures/fig_anchored_data.csv', 'w') as fh:
    fh.write('dataset,method,test_r2,validity_rate,n_runs\n')
    for ds in ['indoor', 'outdoor']:
        R = refs(ds)
        fh.write(f"{ds},classical_logdistance_refit,{R['classical']:.4f},1.0,1\n")
        fh.write(f"{ds},kan_spline,{kan(ds,'kan'):.4f},,20\n")
        fh.write(f"{ds},kan_auto_symbolic,{kan(ds,'kan_symbolic'):.4f},0.0,20\n")
        for v in ['strict', 'flexible']:
            r2, val, n = anchored(ds, v)
            fh.write(f"{ds},anchored_{v},{r2:.4f},{val:.2f},{n}\n")
        fh.write(f"{ds},monotone_ceiling_isotonic,{R['ceiling']:.4f},1.0,1\n")
        fh.write(f"{ds},blackbox_ceiling_gbm,{R['gbm']:.4f},,1\n")
print(open('figures/fig_anchored_data.csv').read())
