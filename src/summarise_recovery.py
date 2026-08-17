import json, glob
import numpy as np


def load(pat):
    return [json.load(open(f)) for f in glob.glob(pat)]


def rate(rs, fn):
    return np.mean([fn(r) for r in rs]) if rs else float('nan')


print('=== D3 recovery rate (20 seeds at the key noise levels) ===')
print(f"{'sig':>4} | {'N':>3}{'KAN R2':>9}{'KAN valid':>11}{'KAN L3':>8} | {'N':>3}{'PySR R2':>9}{'PySR valid':>12}{'PySR L3':>9}")
for sg in [0, 1, 2, 4, 8, 12]:
    k = load(f'rec/noise_sg{sg}_s*.json')
    p = load(f'rec_pysr/noise_sg{sg}_s*.json')
    print(f"{sg:>4} | {len(k):>3}{np.nanmean([r.get('r2_symbolic', np.nan) if r.get('r2_symbolic') is not None else np.nan for r in k]):>9.3f}"
          f"{rate(k, lambda r: r.get('level', 1) >= 2):>11.2f}{rate(k, lambda r: r.get('level', 1) == 3):>8.2f} | "
          f"{len(p):>3}{rate(p, lambda r: r['r2_symbolic']):>9.3f}"
          f"{rate(p, lambda r: r.get('level', 1) >= 2):>12.2f}{rate(p, lambda r: r.get('level', 1) == 3):>9.2f}")

allk = load('rec/noise_*.json') + load('rec/size_*.json')
allp = load('rec_pysr/noise_*.json') + load('rec_pysr/size_*.json')
allnt = load('rec_pysr/notrig_*.json')
print()
for nm, rs in [('KAN  ', allk), ('PySR ', allp), ('PySR-notrig', allnt)]:
    print(f"{nm}: n={len(rs):>3}  L3={sum(r.get('level') == 3 for r in rs)}  "
          f"valid={rate(rs, lambda r: r.get('level', 1) >= 2):.2f}  "
          f"trig={100 * rate(rs, lambda r: bool(r.get('has_trig'))):.0f}%  "
          f"nested={100 * rate(rs, lambda r: bool(r.get('nested'))):.0f}%  "
          f"missing d/f={100 * rate(rs, lambda r: r.get('mono_f') is None or r.get('mono_d') is None):.0f}%")
total = len(allk) + len(allp) + len(allnt)
l3 = sum(r.get('level') == 3 for r in allk + allp + allnt)
print(f"\n{total} discovery runs in total, exact structure recovered {l3} times "
      f"({100*l3/total:.1f}%)")
