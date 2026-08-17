"""
Figure: extrapolation reliability.
One panel per dataset; grouped bars give test MAE for interpolation and the two
extrapolation directions. Black-box models win at interpolation and lose outside the
training range; the anchored model degrades least.
"""
import json, glob

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# categorical palette slots 1-3 (validated for all-pairs separation)
C = {'interp': '#2a78d6', 'extrap_far': '#eb6834', 'extrap_near': '#1baf7a'}
LBL = {'interp': 'Interpolation (random split)',
       'extrap_far': 'Extrapolate to far $d$',
       'extrap_near': 'Extrapolate to near $d$'}
METHODS = [('classical', 'Classical\nlog-distance'), ('anchored', 'Anchored\n(ours)'),
           ('kan_symbolic', 'KAN auto-\nsymbolic'), ('kan_spline', 'KAN spline\n(black box)'),
           ('gbm', 'GBM\n(black box)')]

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 7.4, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9a9a95', 'axes.linewidth': 0.8,
    'grid.color': '#e6e6e2', 'grid.linewidth': 0.6,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight',
})


def get(ds, sp, m):
    rs = [json.load(open(f)) for f in glob.glob(f'results/extrapolation/{ds}_{sp}_s*.json')]
    v = [r['methods'][m]['MAE'] for r in rs if r['methods'].get(m, {}).get('MAE') is not None]
    return float(np.mean(v)) if v else np.nan


fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
x = np.arange(len(METHODS)); w = 0.26
for ax, ds, title in zip(axes, ['indoor', 'outdoor'],
                         ['(a) Indoor  (PL–$d$ monotone, $\\rho_s$=0.86)',
                          '(b) Outdoor  (PL–$d$ non-monotone, $\\rho_s$=0.39)']):
    for i, sp in enumerate(['interp', 'extrap_far', 'extrap_near']):
        vals = [get(ds, sp, m) for m, _ in METHODS]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.9, color=C[sp], label=LBL[sp],
                      edgecolor='white', linewidth=1.0, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f'{v:.1f}',
                    ha='center', fontsize=6.2, color='#52514e')
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in METHODS])
    ax.set_ylabel('Test MAE [dB]')
    ax.set_ylim(0, 19)
    ax.grid(axis='y', zorder=0); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=6, fontsize=8.4)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig('figures/fig_extrapolation.pdf')

with open('figures/fig_extrapolation_data.csv', 'w') as fh:
    fh.write('dataset,method,interp_MAE,extrap_far_MAE,extrap_near_MAE,degradation_far,degradation_near\n')
    for ds in ['indoor', 'outdoor']:
        for m, _ in METHODS:
            i_, f_, n_ = get(ds, 'interp', m), get(ds, 'extrap_far', m), get(ds, 'extrap_near', m)
            fh.write(f'{ds},{m},{i_:.3f},{f_:.3f},{n_:.3f},{f_/i_:.3f},{n_/i_:.3f}\n')
print(open('figures/fig_extrapolation_data.csv').read())
