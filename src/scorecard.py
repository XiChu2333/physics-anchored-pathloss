"""
Trustworthiness scorecard for automated pathloss model discovery.
Computes three automatable dimensions over archived discovered expressions:
  D1 physical validity : monotonicity rate in d and f, oscillatory-term detection,
                         numerical health -> validity score
  D2 structural stability: distribution of structural signatures (multiset of function
                         types), dominant-structure share, normalised entropy
  D3 complexity        : node count of the sympy expression
Usage: python scorecard.py    (reads results/kan/*.json)
"""
import json, glob, math, re
from collections import Counter

import numpy as np
import sympy as sp

# Variable semantics per dataset (sympy symbol -> physical quantity). All scalings used
# are monotonically increasing, so they do not change the sign of the derivatives.
VARMAP = {
    'ci':      {'x_1': 'f', 'x_2': 'n', 'x_3': 'd', 'x_4': 'X'},
    'abg':     {'x_1': 'alpha', 'x_2': 'gamma', 'x_3': 'beta', 'x_4': 'f', 'x_5': 'd', 'x_6': 'X'},
    'indoor':  {'x_1': 'nw', 'x_2': 'nf', 'x_3': 'd', 'x_4': 'f'},
    'outdoor': {'x_1': 'hed', 'x_2': 'd', 'x_3': 'f'},
}
# Input domain, matching what was fed to the KAN during reproduction
DOMAIN = {
    'ci':      (-1.7, 1.7),    # standardised
    'abg':     (0.0, 1.0),     # min-max scaled
    'indoor':  None,           # raw units, see RAW_RANGE
    'outdoor': None,
}
RAW_RANGE = {
    'indoor':  {'x_1': (0, 3), 'x_2': (1, 4), 'x_3': (6.47, 105.25), 'x_4': (868.1, 868.5)},
    'outdoor': {'x_1': (0.2, 3), 'x_2': (27.66, 170.44), 'x_3': (868.1, 868.5)},
}
OSC = ('sin', 'cos', 'tan')
N_MC = 2000
RNG = np.random.default_rng(0)


def parse(formula):
    return sp.sympify(formula.replace('log10', 'LOG10'), locals={'LOG10': lambda a: sp.log(a, 10)})


def sample_domain(ds, syms):
    pts = {}
    for s in syms:
        name = str(s)
        if DOMAIN[ds] is not None:
            lo, hi = DOMAIN[ds]
        else:
            lo, hi = RAW_RANGE[ds].get(name, (0, 1))
        pts[s] = RNG.uniform(lo, hi, N_MC)
    return pts


def monotonicity(expr, ds):
    """Return {quantity: share of samples with derivative >= 0}, for d and f only."""
    syms = sorted(expr.free_symbols, key=str)
    if not syms:
        return {}
    pts = sample_domain(ds, syms)
    out = {}
    for s in syms:
        phys = VARMAP[ds].get(str(s))
        if phys not in ('d', 'f'):
            continue
        d = sp.diff(expr, s)
        fn = sp.lambdify(syms, d, 'numpy')
        try:
            with np.errstate(all='ignore'):
                v = np.asarray(fn(*[pts[t] for t in syms]), dtype=complex) * np.ones(N_MC)
            ok = np.isfinite(v.real) & (np.abs(v.imag) < 1e-9)
            if ok.sum() == 0:
                out[phys] = 0.0
                continue
            out[phys] = float((v.real[ok] >= -1e-9).mean())
        except Exception:
            out[phys] = float('nan')
    return out


def numeric_health(expr, ds):
    """Share of domain samples on which the expression is a finite real number."""
    syms = sorted(expr.free_symbols, key=str)
    if not syms:
        return 1.0
    pts = sample_domain(ds, syms)
    fn = sp.lambdify(syms, expr, 'numpy')
    try:
        with np.errstate(all='ignore'):
            v = np.asarray(fn(*[pts[t] for t in syms]), dtype=complex) * np.ones(N_MC)
        return float((np.isfinite(v.real) & (np.abs(v.imag) < 1e-9)).mean())
    except Exception:
        return 0.0


def signature(expr):
    """Structural signature: multiset of function types (log / trig / power / nested)."""
    c = Counter()
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.log):
            c['log'] += 1
        elif isinstance(node, (sp.sin, sp.cos, sp.tan)):
            c['trig'] += 1
        elif isinstance(node, sp.Pow) and node.exp.is_Number:
            c['pow' if node.exp > 0 else 'inv'] += 1
    nested = any(isinstance(n, sp.log) and any(isinstance(m, sp.log) for m in sp.preorder_traversal(n.args[0]))
                 for n in sp.preorder_traversal(expr) if isinstance(n, sp.log))
    if nested:
        c['nested_log'] = 1
    return '+'.join(f'{k}x{v}' for k, v in sorted(c.items())) or 'linear'


def complexity(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def validity_score(mono, osc_free, health):
    """Validity in [0,1]: mean monotonicity rate x no-oscillation x numerical health."""
    m = np.mean([v for v in mono.values() if not math.isnan(v)]) if mono else 0.0
    return float(m * (1.0 if osc_free else 0.0) * health)


def main():
    recs = []
    for fp in glob.glob('runs/*.json') + glob.glob('full_seed*.json'):
        r = json.load(open(fp))
        if not r.get('formula'):
            continue
        ds = r.get('dataset', 'ci')
        try:
            expr = parse(r['formula'])
        except Exception as e:
            print('parse fail', fp, e)
            continue
        mono = monotonicity(expr, ds)
        osc = bool(re.search(r'\b(sin|cos|tan)\b', r['formula']))
        health = numeric_health(expr, ds)
        recs.append(dict(ds=ds, seed=r.get('seed'), sig=signature(expr), cplx=complexity(expr),
                         mono=mono, osc=osc, health=health,
                         validity=validity_score(mono, not osc, health),
                         r2=(r.get('kan_symbolic') or {}).get('R2')))

    print('\n========== Trustworthiness scorecard (KAN auto-symbolic) ==========\n')
    hdr = (f"{'dataset':<10}{'N':>4}{'validity':>10}{'mono_d':>9}{'mono_f':>9}{'trig':>7}"
           f"{'health':>8}{'K':>4}{'dominant':>10}{'H':>6}{'nodes':>8}{'R2':>8}")
    print(hdr)
    print('-' * len(hdr))
    summary = {}
    for ds in ['ci', 'abg', 'indoor', 'outdoor']:
        rs = [r for r in recs if r['ds'] == ds]
        if not rs:
            continue
        sigs = Counter(r['sig'] for r in rs)
        n = len(rs)
        top = sigs.most_common(1)[0][1] / n
        ent = -sum((c / n) * math.log(c / n) for c in sigs.values())
        ent_n = ent / math.log(n) if n > 1 else 0.0
        md = np.mean([r['mono'].get('d', np.nan) for r in rs])
        mf = np.mean([r['mono'].get('f', np.nan) for r in rs])
        row = dict(n=n, validity=np.mean([r['validity'] for r in rs]),
                   mono_d=md, mono_f=mf, osc=np.mean([r['osc'] for r in rs]),
                   health=np.mean([r['health'] for r in rs]),
                   n_struct=len(sigs), top=top, entropy=ent_n,
                   cplx=np.mean([r['cplx'] for r in rs]),
                   r2=np.nanmean([r['r2'] if r['r2'] is not None else np.nan for r in rs]))
        summary[ds] = row
        print(f"{ds:<10}{n:>3} {row['validity']:>8.3f} {md:>8.3f} {mf:>8.3f} {row['osc']:>8.2f} "
              f"{row['health']:>8.3f} {len(sigs):>7} {top:>9.2f} {ent_n:>6.2f} {row['cplx']:>7.1f} {row['r2']:>7.3f}")

    print('\n---------- Structural signature distribution (D2) ----------')
    for ds in ['ci', 'abg', 'indoor', 'outdoor']:
        rs = [r for r in recs if r['ds'] == ds]
        if not rs:
            continue
        print(f'\n[{ds}] n={len(rs)}')
        for sig, c in Counter(r['sig'] for r in rs).most_common():
            print(f'   {c:>2}x  {sig}')

    json.dump({'per_run': [{k: (v if not isinstance(v, dict) else v) for k, v in r.items()} for r in recs],
               'summary': {k: {kk: (None if isinstance(vv, float) and math.isnan(vv) else vv)
                               for kk, vv in v.items()} for k, v in summary.items()}},
              open('trustworthiness_results.json', 'w'), ensure_ascii=False, indent=2, default=float)
    print('\nsaved -> trustworthiness_results.json')


if __name__ == '__main__':
    main()
