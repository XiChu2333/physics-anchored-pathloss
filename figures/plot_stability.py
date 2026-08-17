"""
Figure: structural signatures of the discovered expressions (D2).
Each column stacks the signatures returned by repeated runs of the same configuration.
"""
import json, glob, math
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sympy as sp

# sequential single-hue ramp for structure rank; invalid structures carry a red outline
SEQ = ['#cfe0f5', '#a8c8ee', '#7fa9e4', '#5589d9', '#2a78d6', '#1f5aa3', '#153d70']
INVALID_EDGE = '#e34948'

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9a9a95', 'axes.linewidth': 0.8,
    'grid.color': '#e6e6e2', 'grid.linewidth': 0.6,
    'figure.dpi': 200, 'savefig.bbox': 'tight',
})

LABEL = {'ci': 'CI (synth.)', 'abg': 'ABG (synth.)', 'indoor': 'Indoor (meas.)',
         'outdoor': 'Outdoor (meas.)'}


def signature(formula):
    expr = sp.sympify(formula.replace('log10', 'LOG10'), locals={'LOG10': lambda a: sp.log(a, 10)})
    c = Counter()
    for nd in sp.preorder_traversal(expr):
        if isinstance(nd, sp.log):
            c['log'] += 1
        elif isinstance(nd, (sp.sin, sp.cos, sp.tan)):
            c['trig'] += 1
    nested = any(any(isinstance(m, sp.log) for m in sp.preorder_traversal(nd.args[0]))
                 for nd in sp.preorder_traversal(expr) if isinstance(nd, sp.log))
    parts = [f"{c['log']} log"]
    if nested:
        parts.append('nested')
    if c['trig']:
        parts.append(f"{c['trig']} trig")
    return ' + '.join(parts), c['trig'] > 0


def main():
    data = defaultdict(list)
    for fp in glob.glob('results/kan/*.json') + glob.glob('results/kan/full_seed*.json'):
        r = json.load(open(fp))
        if r.get('formula'):
            data[r.get('dataset', 'ci')].append(r['formula'])

    order = [d for d in ['ci', 'abg', 'indoor', 'outdoor'] if d in data]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    stats = {}
    for i, ds in enumerate(order):
        sigs = [signature(f) for f in data[ds]]
        cnt = Counter(s for s, _ in sigs)
        invalid = {s for s, inv in sigs if inv}
        n = len(sigs)
        ent = -sum((c / n) * math.log(c / n) for c in cnt.values())
        stats[ds] = dict(n=n, k=len(cnt), top=cnt.most_common(1)[0][1] / n,
                         entropy=max(0.0, ent / math.log(n)) if n > 1 else 0.0,
                         invalid=len(invalid & set(cnt)) and
                                 sum(c for s, c in cnt.items() if s in invalid) / n)
        bottom = 0.0
        for j, (sig, c) in enumerate(cnt.most_common()):
            h = c / n
            ax.bar(i, h, 0.62, bottom=bottom, color=SEQ[min(j, len(SEQ) - 1)],
                   edgecolor=INVALID_EDGE if sig in invalid else 'white',
                   linewidth=1.6 if sig in invalid else 1.2, zorder=3)
            if h > 0.11:
                ax.text(i, bottom + h / 2, sig, ha='center', va='center', fontsize=6.4,
                        color='#0b0b0b' if j < 3 else 'white')
            bottom += h

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LABEL[d] for d in order])
    ax.set_ylabel('Fraction of runs')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', zorder=0); ax.set_axisbelow(True)
    for i, ds in enumerate(order):
        s = stats[ds]
        ax.text(i, 1.02, f"n={s['n']}  K={s['k']}\nH={s['entropy']:.2f}",
                ha='center', va='bottom', fontsize=6.8, color='#52514e')
    ax.set_title('Structural signatures of discovered formulas\n'
                 '(red outline = physically invalid, contains trig)',
                 loc='left', fontsize=8, pad=22)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'fig_stability.{ext}')

    with open('figures/fig_stability_data.csv', 'w') as fh:
        fh.write('dataset,n_runs,n_distinct_structures,dominant_share,norm_entropy,invalid_share\n')
        for ds in order:
            s = stats[ds]
            fh.write(f"{ds},{s['n']},{s['k']},{s['top']:.3f},{s['entropy']:.3f},{s['invalid']:.3f}\n")
    print(open('figures/fig_stability_data.csv').read())


if __name__ == '__main__':
    main()
