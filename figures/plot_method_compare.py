"""
Figure: KAN auto-symbolic against PySR, with and without trigonometric operators.
(a) accuracy vs noise, (b) physical validity vs noise, (c) failure-mode composition.
"""
import json, glob
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# categorical palette slots 1-3; line style and marker provide secondary encoding
M = [
    ('KAN auto-symbolic', 'results/recovery/noise_sg{sg}_s*.json',        '#2a78d6', '-',  'o'),
    ('PySR',              'results/pysr/noise_sg{sg}_s*.json',   '#eb6834', '--', 's'),
    ('PySR (no trig)',    'results/pysr/notrig_sg{sg}_s*.json',  '#1baf7a', '-.', '^'),
]
SIG_ALL = [0, 1, 2, 4, 8, 12]
SIG_ABL = [0, 4, 12]

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9a9a95', 'axes.linewidth': 0.8,
    'grid.color': '#e6e6e2', 'grid.linewidth': 0.6,
    'figure.dpi': 200, 'savefig.bbox': 'tight',
})


def load(pat):
    return [json.load(open(f)) for f in glob.glob(pat)]


def series(pattern, sigmas, fn):
    """Mean of fn over the runs at each sigma, ignoring runs where fn is undefined."""
    xs, ys = [], []
    for sg in sigmas:
        rs = load(pattern.format(sg=sg))
        vals = [v for v in (fn(r) for r in rs) if v is not None and np.isfinite(v)]
        if vals:
            xs.append(sg); ys.append(float(np.mean(vals)))
    return xs, ys


fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.75))

# (a) accuracy
for name, pat, col, ls, mk in M:
    sig = SIG_ALL if 'notrig' not in pat else SIG_ABL
    xs, ys = series(pat, sig, lambda r: r.get('r2_symbolic'))
    axes[0].plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.5, lw=1.8, label=name,
                 markeredgecolor='white', markeredgewidth=0.7, clip_on=False, zorder=3)
axes[0].set_ylabel(r'Symbolic-stage $R^2$')
axes[0].set_ylim(0.35, 1.02)
axes[0].set_title('(a) Accuracy', loc='left', pad=6)

# (b) validity
for name, pat, col, ls, mk in M:
    sig = SIG_ALL if 'notrig' not in pat else SIG_ABL
    xs, ys = series(pat, sig, lambda r: r.get('level', 1) >= 2)
    axes[1].plot(xs, ys, color=col, ls=ls, marker=mk, ms=4.5, lw=1.8, label=name,
                 markeredgecolor='white', markeredgewidth=0.7, clip_on=False, zorder=3)
axes[1].set_ylabel('Physical validity rate')
axes[1].set_ylim(-0.03, 0.85)
axes[1].set_title('(b) Validity', loc='left', pad=6)
axes[1].annotate('exact recovery (L3) $\\approx$ 0 for all methods',
                 xy=(0.03, 0.94), xycoords='axes fraction', ha='left', fontsize=7.2,
                 color='#52514e')

for ax in axes[:2]:
    ax.set_xlabel(r'Shadow-fading noise $\sigma$ [dB]')
    ax.grid(axis='y', zorder=0); ax.set_axisbelow(True)

# (c) failure modes, compared on the same sigma grid {0,4,12}
groups = ['Trig\nterms', 'Nested\nlog', 'Missing\nd or f']
data = {}
for name, pat, col, ls, mk in M:
    rs = sum([load(pat.format(sg=s)) for s in SIG_ABL], [])
    data[name] = [
        np.mean([bool(r.get('has_trig')) for r in rs]),
        np.mean([bool(r.get('nested')) for r in rs]),
        np.mean([r.get('mono_f') is None or r.get('mono_d') is None for r in rs]),
    ]
x = np.arange(len(groups)); w = 0.26
for i, (name, pat, col, ls, mk) in enumerate(M):
    bars = axes[2].bar(x + (i - 1) * w, data[name], w * 0.92, color=col, label=name,
                       edgecolor='white', linewidth=1.0, zorder=3)
    for b, v in zip(bars, data[name]):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.0%}',
                     ha='center', fontsize=6.6, color='#52514e')
axes[2].set_xticks(x); axes[2].set_xticklabels(groups)
axes[2].set_ylabel('Fraction of runs')
axes[2].set_ylim(0, 0.85)
axes[2].grid(axis='y', zorder=0); axes[2].set_axisbelow(True)
axes[2].set_title(r'(c) Failure modes ($\sigma \in \{0,4,12\}$)', loc='left', pad=6)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.13), columnspacing=2.0, handlelength=2.4)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(f'fig_method_compare.{ext}')

# accompanying data table
with open('figures/fig_method_compare_data.csv', 'w') as fh:
    fh.write('method,sigma,n_runs,r2_symbolic,validity_L2plus,recovery_L3,trig,nested,missing_var\n')
    for name, pat, col, ls, mk in M:
        for sg in (SIG_ALL if 'notrig' not in pat else SIG_ABL):
            rs = load(pat.format(sg=sg))
            if not rs:
                continue
            fh.write(f"{name},{sg},{len(rs)},{np.nanmean([r.get('r2_symbolic', np.nan) if r.get('r2_symbolic') is not None else np.nan for r in rs]):.4f},"
                     f"{np.mean([r.get('level',1)>=2 for r in rs]):.3f},"
                     f"{np.mean([r.get('level',1)==3 for r in rs]):.3f},"
                     f"{np.mean([bool(r.get('has_trig')) for r in rs]):.3f},"
                     f"{np.mean([bool(r.get('nested')) for r in rs]):.3f},"
                     f"{np.mean([r.get('mono_f') is None or r.get('mono_d') is None for r in rs]):.3f}\n")
print(open('figures/fig_method_compare_data.csv').read())
