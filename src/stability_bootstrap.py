"""
Stability of M2 template selection under data perturbation.
The selection is deterministic given the data, so the meaningful test is whether it
picks the same structure on a resampled training set. B bootstrap resamples are drawn
and the distribution of selected templates is reported.
"""
import json
from collections import Counter

import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

from stability import load, fit_backbone, TEMPLATES, fit_template

B = 30
out = {}
for ds in ['indoor', 'outdoor']:
    X, y, itr, ite = load(ds)
    d = X['d'].values
    rng = np.random.default_rng(0)
    picks = []
    for b in range(B):
        idx = rng.choice(itr, size=len(itr), replace=True)
        pl0, bb = fit_backbone(d[idx], y[idx])
        r = y[idx] - (pl0 + bb * np.log10(d[idx]))
        Xb = X.iloc[idx].reset_index(drop=True)
        kf = KFold(n_splits=5, shuffle=True, random_state=0)
        best, bestcv = None, np.inf
        for tpl in TEMPLATES[ds]:
            cv = []
            for a, c in kf.split(Xb):
                p, _ = fit_template(tpl, Xb.iloc[a].reset_index(drop=True), r[a])
                with np.errstate(all='ignore'):
                    pr = tpl[2](p, Xb.iloc[c].reset_index(drop=True))
                cv.append(np.mean(np.nan_to_num(pr - r[c], nan=1e6) ** 2))
            m = float(np.mean(cv))
            if m < bestcv:
                best, bestcv = tpl[0], m
        picks.append(best)
    cnt = Counter(picks)
    out[ds] = dict(n_bootstrap=B, n_distinct=len(cnt), dominant=cnt.most_common(1)[0][0],
                   dominant_share=cnt.most_common(1)[0][1] / B, dist=dict(cnt))
    print(f"[{ds}] bootstrap={B}  distinct={len(cnt)}  dominant={cnt.most_common(1)[0][0]} "
          f"({cnt.most_common(1)[0][1]}/{B})")
    for k, v in cnt.most_common():
        print(f"      {v:>2}x  {k}")

json.dump(out, open('m2_bootstrap.json', 'w'), ensure_ascii=False, indent=2)
