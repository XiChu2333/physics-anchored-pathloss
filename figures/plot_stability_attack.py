"""
Figure: the stability-accuracy trade-off across the three settings.
(a) dominant-structure share, (b) accuracy against stability.
"""
import json, sys, warnings
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stability import analyse_runs

# categorical palette slots 1-3 (validated for all-pairs separation)
C = {'M0': '#2a78d6', 'M1': '#eb6834', 'M2': '#1baf7a'}
REF = '#e34948'

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9a9a95', 'axes.linewidth': 0.8,
    'grid.color': '#e6e6e2', 'grid.linewidth': 0.6,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight',
})

cons = json.load(open('results/m1_consensus.json'))
boot = json.load(open('results/m2_bootstrap.json'))
tpl = json.load(open('results/m2_templates.json'))

DATA = {}
for ds in ['indoor', 'outdoor']:
    recs = analyse_runs(ds, 'strict', pattern=f'results/stability/{ds}_s*.json')
    c0 = Counter(r['short'] for r in recs)
    c1 = Counter(t['structure'] for t in cons[ds]['trials'])
    DATA[ds] = {
        'M0': dict(share=c0.most_common(1)[0][1] / len(recs), k=len(c0), n=len(recs),
                   r2=float(np.mean([r['R2'] for r in recs]))),
        'M1': dict(share=c1.most_common(1)[0][1] / len(cons[ds]['trials']), k=len(c1),
                   n=len(cons[ds]['trials']),
                   r2=float(np.mean([t['R2'] for t in cons[ds]['trials']]))),
        'M2': dict(share=boot[ds]['dominant_share'], k=boot[ds]['n_distinct'],
                   n=boot[ds]['n_bootstrap'], r2=tpl[ds]['R2']),
    }

LBL = {'M0': 'M0  single run', 'M1': 'M1  consensus (5 votes)', 'M2': 'M2  template + CV'}
MK = {'M0': 'o', 'M1': 's', 'M2': 'D'}

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))

# (a) dominant-structure share
ax = axes[0]
x = np.arange(2); w = 0.26
for i, m in enumerate(['M0', 'M1', 'M2']):
    vals = [DATA[ds][m]['share'] for ds in ['indoor', 'outdoor']]
    bars = ax.bar(x + (i - 1) * w, vals, w * 0.9, color=C[m], label=LBL[m],
                  edgecolor='white', linewidth=1.0, zorder=3)
    for b, v, ds in zip(bars, vals, ['indoor', 'outdoor']):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02,
                f"{v:.0%}\nK={DATA[ds][m]['k']}", ha='center', fontsize=6.4, color='#52514e')
ax.set_xticks(x); ax.set_xticklabels(['Indoor', 'Outdoor'])
ax.set_ylabel('Dominant-structure share')
ax.set_ylim(0, 1.22); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(axis='y', zorder=0); ax.set_axisbelow(True)
ax.set_title('(a) Structural agreement', loc='left', pad=6)

# (b) stability against accuracy
ax = axes[1]
for ds, ls in [('indoor', '-'), ('outdoor', '--')]:
    xs = [DATA[ds][m]['share'] for m in ['M0', 'M1', 'M2']]
    ys = [DATA[ds][m]['r2'] for m in ['M0', 'M1', 'M2']]
    ax.plot(xs, ys, ls, color='#c9c9c4', lw=1.2, zorder=1)
    for m, xv, yv in zip(['M0', 'M1', 'M2'], xs, ys):
        ax.plot(xv, yv, marker=MK[m], ms=7, color=C[m], markerfacecolor=C[m],
                markeredgecolor='white', markeredgewidth=1.0, zorder=3)
    ax.annotate(ds, xy=(xs[-1], ys[-1]), xytext=(4, -10), textcoords='offset points',
                fontsize=7, color='#52514e')
# reference point: the published method, accurate but never valid
ax.plot(0.85, 0.756, marker='X', ms=8, color=REF, markerfacecolor='white',
        markeredgewidth=1.8, zorder=3)
ax.annotate('KAN auto-symbolic\n(indoor, 0% valid)', xy=(0.85, 0.756), xytext=(-6, 10),
            textcoords='offset points', fontsize=6.6, color=REF, ha='right')
ax.set_xlabel('Dominant-structure share (stability)')
ax.set_ylabel(r'Test $R^2$')
ax.set_xlim(0.05, 1.08); ax.set_ylim(-0.02, 0.88)
ax.grid(zorder=0); ax.set_axisbelow(True)
ax.set_title('(b) Stability–accuracy trade-off', loc='left', pad=6)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.11))
fig.tight_layout()
fig.savefig('figures/fig_stability_attack.pdf')

with open('figures/fig_stability_attack_data.csv', 'w') as fh:
    fh.write('dataset,method,n_units,n_distinct_structures,dominant_share,test_r2\n')
    for ds in ['indoor', 'outdoor']:
        for m in ['M0', 'M1', 'M2']:
            v = DATA[ds][m]
            fh.write(f"{ds},{m},{v['n']},{v['k']},{v['share']:.3f},{v['r2']:.4f}\n")
print(open('figures/fig_stability_attack_data.csv').read())
