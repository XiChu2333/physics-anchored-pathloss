"""
Figure: recovery rate and accuracy against noise level and training-set size.
Two panels:
  (a) recovery rate and R2 against shadow-fading noise sigma
  (b) recovery rate and R2 against training-set size
Accuracy stays high while exact recovery stays near zero.
"""
import json, glob
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# validated categorical palette; line style and marker give print- and CVD-safe encoding
C = {'r2s': '#2a78d6', 'r2y': '#eb6834', 'l2': '#1baf7a', 'l3': '#eda100'}
SPEC = {  # key: (label, color, linestyle, marker)
    'r2_spline':   ('KAN spline $R^2$',        C['r2s'], '-',  'o'),
    'r2_symbolic': ('Post-symbolic $R^2$',     C['r2y'], '-',  's'),
    'lvl2':        ('Validity rate (L2+)',     C['l2'],  '--', '^'),
    'lvl3':        ('Recovery rate (L3)',      C['l3'],  '-.', 'D'),
}

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9a9a95', 'axes.linewidth': 0.8,
    'grid.color': '#e6e6e2', 'grid.linewidth': 0.6,
    'figure.dpi': 200, 'savefig.bbox': 'tight',
})


def collect(pattern, keyfn):
    g = defaultdict(list)
    for fp in glob.glob(pattern):
        r = json.load(open(fp))
        g[keyfn(r)].append(r)
    out = {}
    for k, rs in sorted(g.items()):
        out[k] = dict(
            n=len(rs),
            r2_spline=np.mean([r['r2_spline'] for r in rs]),
            r2_symbolic=np.mean([r.get('r2_symbolic', np.nan) for r in rs]),
            r2_symbolic_std=np.std([r.get('r2_symbolic', np.nan) for r in rs]),
            lvl3=np.mean([r.get('level', 1) == 3 for r in rs]),
            lvl2=np.mean([r.get('level', 1) >= 2 for r in rs]),
        )
    return out


def panel(ax, xs, data, xlabel, logx=False):
    for key, (label, col, ls, mk) in SPEC.items():
        ys = [max(-0.05, data[x][key]) for x in xs]
        ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4.5,
                linewidth=1.8, label=label, clip_on=False, zorder=3,
                markeredgecolor='white', markeredgewidth=0.7)
    if logx:
        ax.set_xscale('log')
        ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.05, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis='y', zorder=0)
    ax.set_axisbelow(True)


def main():
    noise = collect('results/recovery/noise_sg*_s*.json', lambda r: r['sigma'])
    size = collect('results/recovery/size_n*_s*.json', lambda r: r['n_train'])
    # the size panel reuses the sigma=4 point (n=1000) from the noise sweep
    n4 = collect('results/recovery/noise_sg4_s*.json', lambda r: 1000)
    size.update(n4)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    if noise:
        panel(axes[0], sorted(noise), noise, r'Shadow-fading noise $\sigma$ [dB]')
        axes[0].set_ylabel(r'Rate  /  $R^2$')
        axes[0].set_title('(a) Effect of noise level', loc='left', pad=6)
    if size:
        panel(axes[1], sorted(size), size, 'Training set size', logx=True)
        axes[1].set_title(r'(b) Effect of sample size ($\sigma$ = 4 dB)', loc='left', pad=6)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.14), columnspacing=1.6, handlelength=2.4)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'fig_recovery.{ext}')

    # export the accompanying data table
    with open('figures/fig_recovery_data.csv', 'w') as fh:
        fh.write('panel,x,n_runs,r2_spline,r2_symbolic,valid_rate_L2plus,recovery_rate_L3\n')
        for tag, d in (('noise_sigma', noise), ('train_size', size)):
            for x in sorted(d):
                v = d[x]
                fh.write(f"{tag},{x},{v['n']},{v['r2_spline']:.4f},{v['r2_symbolic']:.4f},"
                         f"{v['lvl2']:.3f},{v['lvl3']:.3f}\n")
    print(open('figures/fig_recovery_data.csv').read())


if __name__ == '__main__':
    main()
