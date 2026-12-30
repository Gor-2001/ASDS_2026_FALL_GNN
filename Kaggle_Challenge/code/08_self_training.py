"""Step 8: self-training. Predictions for unlabeled pairs become the soft-edge weights
of the next pass; the test predictions of all passes are averaged.

Usage: python 08_self_training.py <data_dir> <output.csv>
"""
import sys
import numpy as np
from link_features import load, make_splits, build, fit_predict, save_half

data_dir, out = sys.argv[1:3]
u, v, y, ut, vt = load(data_dir)
preds = []
for seed in range(2):
    splits = make_splits(u, v, y, 'connected', np.random.default_rng(seed))
    q, qt = np.full(len(y), .5), np.full(len(ut), .5)       # first pass: every soft edge weighs 0.5
    for step in range(3):
        F, idx, F_test = build(u, v, y, ut, vt, splits, q, qt)
        if step == 0:
            F0, F0_test = F, F_test
        else:                                               # keep the first-pass features as well
            F, F_test = np.c_[F0, F], np.c_[F0_test, F_test]
        oof, test = fit_predict(F, idx, y, F_test)
        preds.append(test)
        ok = ~np.isnan(oof)
        print('seed', seed, 'pass', step + 1, 'CV accuracy', ((oof[ok] > .5) == y[ok]).mean().round(4), flush=True)
        q, qt = np.nan_to_num(oof, nan=.5), test
save_half(np.mean(preds, 0), ut, vt, out)
