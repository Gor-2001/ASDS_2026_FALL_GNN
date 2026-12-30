"""Step 7: soft-edge features, averaging models trained on two kinds of hidden pairs.

Usage: python 07_soft_edges_v2.py <data_dir> <output.csv>
"""
import sys
import numpy as np
from link_features import load, make_splits, build, fit_predict, save_half

data_dir, out = sys.argv[1:3]
u, v, y, ut, vt = load(data_dir)
ranks = []
for scheme in ('connected', 'random'):
    splits = make_splits(u, v, y, scheme, np.random.default_rng(0))
    F, idx, F_test = build(u, v, y, ut, vt, splits, np.full(len(y), .5), np.full(len(ut), .5))
    oof, test = fit_predict(F, idx, y, F_test, seeds=3)
    ranks.append(test.argsort().argsort() / len(test))
    ok = ~np.isnan(oof)
    print(scheme, 'CV accuracy', ((oof[ok] > .5) == y[ok]).mean().round(4), flush=True)
save_half(np.mean(ranks, 0), ut, vt, out)
