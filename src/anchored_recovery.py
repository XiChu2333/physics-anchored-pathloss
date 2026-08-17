"""
Closed-loop experiment: structure recovery of the anchored method on CI synthetic data.

Target: PL = 20*log10(4*pi*f/c) + 10*n*log10(d) + X, with f, n, d, X varying per sample.

Two backbones of differing difficulty:
  BB-simple : c0 + c1·log10(f) + c2·log10(d)
              -> the correction must discover that the pathloss exponent is driven by the
                 variable n, i.e. the interaction n*log10(d), plus the additive X term.
  BB-full   : c0 + c1·log10(f) + c2·n·log10(d)
              -> the interaction is already in the backbone, so only X remains; this tests
                 whether the method avoids discovering more than is there.

Recovery criteria:
  BB-simple : selected template contains both n*log10(d) and X, and c1 in [16,24]
  BB-full   : selected template is a*X, with c1 in [16,24] and c2 in [8,12]
Stability: B bootstrap resamples of the training split, counting selection agreement.

Usage: python anchored_recovery.py --sigma 0 --backbone simple
"""
import argparse, json, warnings
from collections import Counter

import numpy as np
from scipy import constants
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.optimize import lsq_linear

warnings.filterwarnings('ignore')


# ------------------------------------------------------------------ data
def make_data(n_train, sigma, seed):
    rng = np.random.default_rng(seed)
    N = int(n_train * 1.25)
    f = rng.uniform(2e9, 7.3e10, N)
    n = rng.uniform(2, 6, N)
    d = rng.uniform(1, 500, N)
    X = rng.uniform(4, 12, N)
    y = 20 * np.log10(4 * np.pi * f / constants.c) + 10 * n * np.log10(d) + X
    if sigma > 0:
        y = y + rng.normal(0, sigma, N)
    cols = dict(f=f, n=n, d=d, X=X)
    return cols, y, np.arange(n_train), np.arange(n_train, N)


# ------------------------------------------------------------------ backbone
def backbone_design(cols, kind):
    lf, ld = np.log10(cols['f']), np.log10(cols['d'])
    if kind == 'simple':
        return np.column_stack([np.ones_like(lf), lf, ld]), ['c0', 'c1(log f)', 'c2(log d)']
    return (np.column_stack([np.ones_like(lf), lf, cols['n'] * ld]),
            ['c0', 'c1(log f)', 'c2(n·log d)'])


def fit_backbone(A, y):
    """Non-negativity is enforced on the physical coefficients; the intercept is free."""
    lo = np.array([-np.inf, 0.0, 0.0])
    hi = np.array([np.inf, np.inf, np.inf])
    return lsq_linear(A, y, bounds=(lo, hi)).x


# ------------------------------------------------------------------ template library
def sub(cols, idx):
    return {k: v[idx] for k, v in cols.items()}


TPL = [
    ('zero',                     lambda c: np.zeros(len(c['X']))[:, None]),
    ('a*X',                      lambda c: c['X'][:, None]),
    ('a*n',                      lambda c: c['n'][:, None]),
    ('a*log10(d)',               lambda c: np.log10(c['d'])[:, None]),
    ('a*n*log10(d)',             lambda c: (c['n'] * np.log10(c['d']))[:, None]),
    ('a*X + b*n',                lambda c: np.column_stack([c['X'], c['n']])),
    ('a*n*log10(d) + b*X',       lambda c: np.column_stack([c['n'] * np.log10(c['d']), c['X']])),
    ('a*n*log10(d) + b*log10(d)', lambda c: np.column_stack([c['n'] * np.log10(c['d']), np.log10(c['d'])])),
    ('a*n*log10(d) + b*X + c*n', lambda c: np.column_stack([c['n'] * np.log10(c['d']), c['X'], c['n']])),
    ('a*log10(f)',               lambda c: np.log10(c['f'])[:, None]),
    ('a*n*log10(d) + b*log10(d) + c*X',
     lambda c: np.column_stack([c['n'] * np.log10(c['d']), np.log10(c['d']), c['X']])),
]


def design(name, fn, cols):
    """Template design matrix, always with an intercept column: the backbone absorbs the
    mean of the residual, so the correction needs an intercept to stay unbiased."""
    one = np.ones((len(cols['X']), 1))
    if name == 'zero':
        return one
    return np.column_stack([one, fn(cols)])


def fit_tpl(name, fn, cols, r):
    D = design(name, fn, cols)
    coef, *_ = np.linalg.lstsq(D, r, rcond=None)
    return coef, float(np.mean((D @ coef - r) ** 2))


def usable_templates(kind):
    """The library must be linearly independent of the backbone: when the backbone already
    contains n*log10(d), templates repeating that term are excluded."""
    if kind == 'simple':
        return TPL
    return [(n, f) for n, f in TPL if 'n*log10(d)' not in n]


def select_template(cols, r, kind='simple', n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    idx = np.arange(len(r))
    scores = []
    for name, fn in usable_templates(kind):
        cv = []
        for a, b in kf.split(idx):
            coef, _ = fit_tpl(name, fn, sub(cols, a), r[a])
            pred = design(name, fn, sub(cols, b)) @ coef
            cv.append(np.mean((pred - r[b]) ** 2))
        scores.append((name, float(np.mean(cv))))
    scores.sort(key=lambda t: t[1])
    return scores[0][0], scores


def recovered(kind, name, bb):
    c1 = bb[1]
    if kind == 'simple':
        return ('n*log10(d)' in name and 'X' in name) and (16 <= c1 <= 24)
    return (name == 'a*X') and (16 <= c1 <= 24) and (8 <= bb[2] <= 12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sigma', type=float, default=0.0)
    p.add_argument('--n-train', type=int, default=1000)
    p.add_argument('--backbone', choices=['simple', 'full'], default='simple')
    p.add_argument('--bootstrap', type=int, default=30)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    a = p.parse_args()

    cols, y, itr, ite = make_data(a.n_train, a.sigma, a.seed)
    ctr, cte = sub(cols, itr), sub(cols, ite)
    A, names = backbone_design(cols, a.backbone)
    bb = fit_backbone(A[itr], y[itr])
    r_tr = y[itr] - A[itr] @ bb

    pick, ranking = select_template(ctr, r_tr, a.backbone)
    fn = dict(TPL)[pick]

    # Two-stage: once the structure is chosen, refit backbone and correction jointly,
    # which removes the bias of the two-step fit.
    def joint(idx_cols, idx):
        D = design(pick, fn, idx_cols)
        return np.column_stack([A[idx], D[:, 1:]]) if D.shape[1] > 1 else A[idx]

    Jtr = joint(ctr, itr)
    lo = np.full(Jtr.shape[1], -np.inf); hi = np.full(Jtr.shape[1], np.inf)
    lo[1] = 0.0; lo[2] = 0.0                      # physical coefficients stay non-negative
    theta = lsq_linear(Jtr, y[itr], bounds=(lo, hi)).x
    bb = theta[:3]
    coef = theta[3:]
    pred = joint(cte, ite) @ theta

    # bootstrap structural stability
    rng = np.random.default_rng(0)
    picks = []
    for _ in range(a.bootstrap):
        bidx = rng.choice(len(itr), size=len(itr), replace=True)
        cb = sub(ctr, bidx)
        Ab = A[itr][bidx]
        bbb = fit_backbone(Ab, y[itr][bidx])
        rb = y[itr][bidx] - Ab @ bbb
        picks.append(select_template(cb, rb, a.backbone)[0])
    cnt = Counter(picks)

    rec = dict(sigma=a.sigma, n_train=a.n_train, backbone=a.backbone, seed=a.seed,
               backbone_coef={n: round(float(v), 3) for n, v in zip(names, bb)},
               selected=pick, tpl_coef=[round(float(v), 4) for v in coef],
               R2=float(r2_score(y[ite], pred)),
               recovered=bool(recovered(a.backbone, pick, bb)),
               boot_distinct=len(cnt), boot_dominant=cnt.most_common(1)[0][0],
               boot_share=cnt.most_common(1)[0][1] / a.bootstrap,
               cv_ranking=[(n, round(c, 3)) for n, c in ranking[:4]])
    if a.out:
        json.dump(rec, open(a.out, 'w'), ensure_ascii=False, indent=2)
    print(f"[BB-{a.backbone} sigma={a.sigma}] selected={pick}  recovered={rec['recovered']}  "
          f"R2={rec['R2']:.4f}  backbone={rec['backbone_coef']}  "
          f"bootstrap-agreement={rec['boot_share']:.0%} ({cnt.most_common(1)[0][0]})")


if __name__ == '__main__':
    main()
