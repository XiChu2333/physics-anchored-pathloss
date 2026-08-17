import json, glob
import numpy as np


def load(pat):
    return [json.load(open(f)) for f in glob.glob(pat)]


def rate(rs, fn):
    return np.mean([fn(r) for r in rs]) if rs else float('nan')


print('=== Ablation: PySR without trigonometric operators (sigma in {0,4,12}, 8 seeds) ===')
print(f"{'sig':>4} | {'trig R2':>8}{'L2+':>7}{'L3':>6} | {'notrig R2':>10}{'L2+':>7}{'L3':>6}")
for sg in [0, 4, 12]:
    a = load(f'rec_pysr/noise_sg{sg}_s*.json')
    b = load(f'rec_pysr/notrig_sg{sg}_s*.json')
    print(f"{sg:>4} | {rate(a, lambda r: r['r2_symbolic']):>8.3f}"
          f"{rate(a, lambda r: r.get('level', 1) >= 2):>7.2f}{rate(a, lambda r: r.get('level', 1) == 3):>6.2f} | "
          f"{rate(b, lambda r: r['r2_symbolic']):>10.3f}"
          f"{rate(b, lambda r: r.get('level', 1) >= 2):>7.2f}{rate(b, lambda r: r.get('level', 1) == 3):>6.2f}")

nt = load('rec_pysr/notrig_*.json')
tr = sum([load(f'rec_pysr/noise_sg{s}_s*.json') for s in [0, 4, 12]], [])
for nm, rs in [('with trig ', tr), ('no trig   ', nt)]:
    print(f"{nm}: n={len(rs)}  L3={sum(r.get('level') == 3 for r in rs)}  "
          f"L2+={rate(rs, lambda r: r.get('level', 1) >= 2):.2f}  "
          f"missing d/f={100 * rate(rs, lambda r: r.get('mono_f') is None or r.get('mono_d') is None):.0f}%  "
          f"nodes={rate(rs, lambda r: r.get('n_nodes', 0)):.1f}  "
          f"R2={rate(rs, lambda r: r['r2_symbolic']):.3f}")

print('\nno-trig, best examples:')
for r in sorted(nt, key=lambda r: -r['r2_symbolic'])[:3]:
    print(f"  sig={r['sigma']:.0f} L{r.get('level')} R2={r['r2_symbolic']:.3f}: {r['formula'][:160]}")
print('\nno-trig, L2 examples:')
for r in [x for x in nt if x.get('level') == 2][:2]:
    print(f"  sig={r['sigma']:.0f} R2={r['r2_symbolic']:.3f}: {r['formula'][:160]}")
