"""Step 9 (final model, public score 0.81699): blend of three models.

  1. LightGBM with self-training: hidden train edges vs non-edges, including unlisted pairs.
  2. LightGBM trained on "test pair vs unlisted pair". About half of the test pairs are edges and
     the rest resemble unlisted pairs, so this ranks edges using the real test distribution.
  3. A relational graph neural network (average of 4 seeds).

Usage: python 09_trees_and_gnn.py <data_dir> <output.csv>
Takes about 8 minutes with a GPU. GPU sums are not bit-exact, so a few pairs may differ between runs.
"""
import sys
import numpy as np
from lightgbm import LGBMClassifier
from link_features import load, make_splits, save_half
from unlisted_features import build_unlisted, listed_mask, FIRST_SOFT_COLUMN
from relational_gnn import gnn_scores


def lgbm(seed, trees=400):
    return LGBMClassifier(n_estimators=trees, learning_rate=.02, num_leaves=15, min_child_samples=30,
                          subsample=.8, subsample_freq=1, colsample_bytree=.4, reg_lambda=5,
                          verbose=-1, random_state=seed, n_jobs=6)


def edge_model(F, idx, labels, F_test, n_train, seeds=2):
    """Model 1: 5 folds grouped by pair; out-of-fold and test probabilities."""
    group = np.where(idx >= 0, idx, n_train + np.arange(len(idx)))
    weight = np.where(labels == 1, 1, (labels == 1).sum() / (labels == 0).sum())
    total, count, test = np.zeros(n_train), np.zeros(n_train), np.zeros(len(F_test))
    for s in range(seeds):
        fold = np.random.default_rng(s).permutation(group.max() + 1)[group] % 5
        for k in range(5):
            tr = fold != k
            m = lgbm(s).fit(F[tr], labels[tr], sample_weight=weight[tr])
            held = ~tr & (idx >= 0)
            np.add.at(total, idx[held], m.predict_proba(F[held])[:, 1])
            np.add.at(count, idx[held], 1)
            test += m.predict_proba(F_test)[:, 1] / 5 / seeds
    return np.where(count > 0, total / np.maximum(count, 1), .5), test


def test_vs_unlisted_model(F_test, n_test, seeds=2):
    """Model 2: every pair is scored by models that did not see it."""
    n, score = len(F_test), np.zeros(len(F_test))
    is_test = np.r_[np.ones(n_test), np.zeros(n - n_test)]
    weight = np.where(is_test == 1, n / n_test / 2, n / (n - n_test) / 2)
    for s in range(seeds):
        fold = np.random.default_rng(s).integers(5, size=n)
        for k in range(5):
            tr = fold != k
            m = lgbm(s, 250).fit(F_test[tr], is_test[tr], sample_weight=weight[tr])
            score[~tr] += m.predict_proba(F_test[~tr])[:, 1] / seeds
    return score


def rank(x):
    return x.argsort().argsort() / len(x)


if __name__ == '__main__':
    data_dir, out = sys.argv[1:3]
    u, v, y, ut, vt = load(data_dir)
    n_test = len(ut)
    splits = make_splits(u, v, y, 'connected', np.random.default_rng(9))
    q, qt = np.full(len(y), .5), np.full(n_test, .5)        # soft-edge weights for the first pass
    trees, contrast = [], []
    for step in range(3):
        F, idx, labels, F_test = build_unlisted(u, v, y, ut, vt, splits, q, qt, np.random.default_rng(9))
        if step == 0:
            F0, F0_test = F, F_test
        else:                                               # first-pass features + re-weighted ones
            F, F_test = np.c_[F0, F[:, FIRST_SOFT_COLUMN:]], np.c_[F0_test, F_test[:, FIRST_SOFT_COLUMN:]]
        oof, test = edge_model(F, idx, labels, F_test, len(y))
        trees.append(rank(test[:n_test]))
        contrast.append(rank(test_vs_unlisted_model(F_test, n_test)[:n_test]))
        q, qt = oof, test[:n_test]
        print('trees: pass', step + 1, 'of 3 done', flush=True)

    mask, pos = listed_mask(u, v, ut, vt), y == 1
    gnn = []
    for seed in range(4):
        gnn.append(gnn_scores(u[pos], v[pos], ut, vt, mask, seed))
        print('GNN: seed', seed + 1, 'of 4 done', flush=True)

    save_half(sum(trees) / 3 + sum(contrast) / 6 + .5 * rank(np.mean(gnn, 0)), ut, vt, out)
    print('saved', out)
