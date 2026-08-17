"""
PySR control experiment, under exactly the same protocol as recovery_kan.py.
Purpose: decide whether near-zero recovery is specific to the KAN auto-symbolic step
or a general limitation. Data generator, L1/L2/L3 criteria and sweep grid are shared
with the KAN experiment (imported from recovery_kan.py).

PySR is configured to match the operator set used by the published DSR pipeline:
  operators: +,-,*,/ and log,sqrt,exp,square,sin,cos. Trigonometric operators are kept
  for fairness, since they are not disabled on the KAN side either.
  maxsize=30, of the same order as the DSR max_length constraint.
Usage: python recovery_pysr.py --sigma 4 --n-train 1000 --seed 0 --out x.json
"""
import argparse, json, re, time, warnings

import numpy as np
import sympy as sp
from sklearn.metrics import r2_score

warnings.filterwarnings('ignore')

from recovery_kan import make_data, DOM, N_MC   # same generator and sampling domain


def analyse_sympy(expr):
    """Same criteria as recovery_kan.analyse, taking a sympy expression (x0..x3)."""
    ren = {}
    for s in expr.free_symbols:
        m = re.fullmatch(r'x(\d+)', str(s))
        if m:
            ren[s] = sp.Symbol(f'x_{int(m.group(1)) + 1}')   # x0 -> x_1, as on the KAN side
    expr = expr.subs(ren)
    syms = {str(s): s for s in expr.free_symbols}
    txt = str(expr)
    has_trig = bool(re.search(r'\b(sin|cos|tan)\b', txt))
    logs = [nd for nd in sp.preorder_traversal(expr) if isinstance(nd, sp.log)]
    nested = any(any(isinstance(m, sp.log) for m in sp.preorder_traversal(nd.args[0])) for nd in logs)
    cnt = {v: sum(1 for nd in logs if syms.get(v) is not None and syms[v] in nd.free_symbols)
           for v in ('x_1', 'x_3')}
    rng = np.random.default_rng(0)
    order = sorted(expr.free_symbols, key=str)
    pts = [rng.uniform(*DOM, N_MC) for _ in order]
    mono = {}
    for v in ('x_1', 'x_3'):
        s = syms.get(v)
        if s is None:
            mono[v] = None
            continue
        try:
            fn = sp.lambdify(order, sp.diff(expr, s), 'numpy')
            with np.errstate(all='ignore'):
                val = np.asarray(fn(*pts), dtype=complex) * np.ones(N_MC)
            ok = np.isfinite(val.real) & (np.abs(val.imag) < 1e-9)
            mono[v] = float((val.real[ok] >= -1e-9).mean()) if ok.sum() else 0.0
        except Exception:
            mono[v] = 0.0
    both = mono['x_1'] is not None and mono['x_3'] is not None
    mmin = min([m for m in mono.values() if m is not None], default=0.0)
    if (not has_trig) and (not nested) and both and cnt['x_1'] == 1 and cnt['x_3'] == 1 and mmin > 0.99:
        lvl = 3
    elif (not has_trig) and both and mmin > 0.95:
        lvl = 2
    else:
        lvl = 1
    n_nodes = sum(1 for _ in sp.preorder_traversal(expr))
    return lvl, dict(has_trig=has_trig, nested=nested, n_log_f=cnt['x_1'], n_log_d=cnt['x_3'],
                     mono_f=mono['x_1'], mono_d=mono['x_3'], n_nodes=n_nodes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sigma', type=float, default=0.0)
    p.add_argument('--n-train', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--iterations', type=int, default=40)
    p.add_argument('--no-trig', action='store_true',
                   help='ablation: drop trigonometric operators from the library')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    from pysr import PySRRegressor

    ds = make_data(a.n_train, a.sigma, a.seed)   # identical data and scaling
    Xtr = ds['train_input'].numpy(); ytr = ds['train_label'].numpy().ravel()
    Xte = ds['test_input'].numpy(); yte = ds['test_label'].numpy().ravel()

    t0 = time.time()
    model = PySRRegressor(
        niterations=a.iterations,
        binary_operators=['+', '-', '*', '/'],
        unary_operators=(['log', 'sqrt', 'exp', 'square'] if a.no_trig
                         else ['log', 'sqrt', 'exp', 'square', 'sin', 'cos']),
        maxsize=30,
        populations=15,
        random_state=a.seed,
        deterministic=False,
        parallelism='serial',
        progress=False,
        verbosity=0,
        temp_equation_file=True,
    )
    model.fit(Xtr, ytr)
    yp = model.predict(Xte)
    rec = dict(method='pysr_notrig' if a.no_trig else 'pysr', sigma=a.sigma, n_train=a.n_train, seed=a.seed,
               r2_symbolic=float(r2_score(yte, yp)), time_s=round(time.time() - t0, 1))
    try:
        expr = model.sympy()
        rec['formula'] = str(expr)
        lvl, diag = analyse_sympy(expr)
        rec['level'] = lvl
        rec.update(diag)
    except Exception as e:
        rec['error'] = repr(e); rec['level'] = 1

    json.dump(rec, open(a.out, 'w'), ensure_ascii=False, indent=2, default=float)
    print(f"[PySR σ={a.sigma} n={a.n_train} s={a.seed}] L{rec.get('level')} "
          f"r2={rec['r2_symbolic']:.3f} t={rec['time_s']}s")


if __name__ == '__main__':
    main()
