"""Shared code for steps 7 and 8: data loading, pair features, training splits and the model.

Idea: every pair listed in train.txt or test.txt is informative, even without its label.
We build two graphs:
  A - known edges only (weight 1)
  W - known edges plus the unlabeled pairs as "soft" edges (weight between 0 and 1)
and compute link-prediction features on both. Only the competition files are used.
"""
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import svds
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold


def load(data_dir):
    """Read the competition files; returns train pairs (u, v, y) and test pairs (ut, vt)."""
    global N, X, Z
    train = pd.read_csv(data_dir + '/train.txt', sep=' ', header=None).values
    test = pd.read_csv(data_dir + '/test.txt', sep=' ', header=None).values
    info = pd.read_csv(data_dir + '/node_information.csv', header=None)
    row = {node: i for i, node in enumerate(info[0])}
    N = len(row)
    to_row = lambda col: np.array([row[a] for a in col])
    X = info.iloc[:, 1:].values.astype(np.float32)          # keyword indicators
    Z = X * np.log(N / (1 + X.sum(0)))                      # TF-IDF, then unit length
    Z = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    return to_row(train[:, 0]), to_row(train[:, 1]), train[:, 2], to_row(test[:, 0]), to_row(test[:, 1])


def dense(a, b, w):
    """Symmetric weighted adjacency matrix without self-loops."""
    M = np.zeros((N, N), np.float32)
    k = a != b
    M[a[k], b[k]] = w[k]
    return np.maximum(M, M.T)


def spectral(M, d, k=64):
    """SVD embedding of the normalised adjacency (raw and unit-length rows)."""
    s = 1 / np.sqrt(np.maximum(d, 1))
    U, sv, _ = svds(sp.csr_matrix(M * s[:, None] * s), k=k, random_state=0)
    E = U * np.sqrt(sv)
    return E, E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def pagerank_matrix(T):
    """Personalised PageRank; row i is the walk restarted from node i."""
    return .15 * np.linalg.inv(np.eye(N, dtype=np.float32) - .85 * T)


def features(pa, pb, ua, ub, uw, na, nb, a, b):
    """Features of the query pairs (a, b), which must be among the unlabeled pairs.

    (pa, pb) known edges; (ua, ub, uw) unlabeled pairs and weights; (na, nb) known non-edges.
    """
    f = []

    def min_max(x, z):                                      # order-independent pair feature
        f.extend([np.minimum(x, z), np.maximum(x, z)])

    A = dense(pa, pb, np.ones(len(pa), np.float32))
    W = dense(np.r_[pa, ua], np.r_[pb, ub], np.r_[np.ones(len(pa)), uw].astype(np.float32))
    G = nx.from_scipy_sparse_array(sp.csr_matrix(A))
    core = np.array([c for _, c in sorted(nx.core_number(G).items())])
    dist = np.minimum(shortest_path(sp.csr_matrix(A), unweighted=True, directed=False), 20)[a, b]
    count = lambda p, q: np.bincount(np.r_[p, q], minlength=N)
    n_unl, n_neg = count(ua, ub), count(na, nb)

    for M in (A, W):
        d = M.sum(1)
        own = M[a, b]                                       # remove the pair's own weight
        di, dj = d[a] - own, d[b] - own
        M2 = M @ M
        cn = M2[a, b]                                                       # common neighbours
        aa = ((M[a] * (1 / np.log(d + 2))) * M[b]).sum(1)                   # Adamic-Adar
        ra = ((M[a] / np.maximum(d, 1e-6)) * M[b]).sum(1)                   # resource allocation
        paths3 = (M2[a] * M[b]).sum(1) - own * (d[a] + d[b] - own)          # paths of length 3
        min_max(di, dj)
        f.extend([di * dj, cn, cn / np.maximum(di + dj - cn, 1e-6), aa, ra,
                  paths3, paths3 / np.maximum(di * dj, 1e-6)])
        T = M / np.maximum(d, 1e-6)[:, None]
        P = pagerank_matrix(T)
        f.append(P[a, b] + P[b, a])
        min_max(P[a, b], P[b, a])
        pr = P.mean(0)
        min_max(pr[a], pr[b])
        E, En = spectral(M, d)
        f.extend([(En[a] * En[b]).sum(1), (E[a] * E[b]).sum(1)])
        K = T @ Z                                           # average keywords of the neighbours
        f.extend([np.maximum((Z[a] * K[b]).sum(1), (Z[b] * K[a]).sum(1)), (K[a] * K[b]).sum(1)])

    f.append(dist)
    min_max(core[a], core[b])
    min_max(n_unl[a] - 1, n_unl[b] - 1)                     # how often each actor is listed
    min_max(n_neg[a], n_neg[b])
    min_max(n_unl[a] + n_neg[a] + A.sum(1)[a], n_unl[b] + n_neg[b] + A.sum(1)[b])
    U = dense(ua, ub, np.ones(len(ua), np.float32))         # neighbours through unlabeled pairs
    f.append((U[a] * U[b]).sum(1))
    f.append((A[a] * U[b]).sum(1) + (U[a] * A[b]).sum(1))
    s = X.sum(1)                                            # keyword features
    f.extend([(X[a] * X[b]).sum(1), (Z[a] * Z[b]).sum(1), s[a] + s[b], np.abs(s[a] - s[b]), (a == b) * 1.])
    return np.column_stack(f).astype(np.float32)


def removable_edges(a, b, n, rng):
    """Pick up to n random edges whose removal keeps the graph connected.

    The training graph is connected, so test edges were never "bridges". We keep a random
    spanning tree (Kruskal with union-find) and choose among the other edges.
    """
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    free = []
    for e in rng.permutation(len(a)):
        r, s = find(a[e]), find(b[e])
        if r == s:
            free.append(e)
        else:
            parent[r] = s
    return np.array(free)[rng.permutation(len(free))[:n]]


def make_splits(u, v, y, scheme, rng, frac=.1, reps=10):
    """Sets of training pairs to hide: plain 10-fold ('random') or connectivity-preserving."""
    if scheme == 'random':
        cv = StratifiedKFold(reps, shuffle=True, random_state=int(rng.integers(1e6)))
        return [h for _, h in cv.split(u, y)]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k = int(frac * len(pos))
    return [np.r_[pos[removable_edges(u[pos], v[pos], k, rng)], rng.choice(neg, k, replace=False)]
            for _ in range(reps)]


def build(u, v, y, ut, vt, splits, q, qt):
    """Training features (each hidden set treated like test pairs) and test features.

    q, qt: soft-edge weights of the train / test pairs while they are unlabeled.
    """
    F, idx = [], []
    for h in splits:
        known = np.ones(len(y), bool)
        known[h] = False
        p, n = known & (y == 1), known & (y == 0)
        F.append(features(u[p], v[p], np.r_[u[h], ut], np.r_[v[h], vt], np.r_[q[h], qt],
                          u[n], v[n], u[h], v[h]))
        idx.append(h)
    p, n = y == 1, y == 0
    return np.vstack(F), np.concatenate(idx), features(u[p], v[p], ut, vt, qt, u[n], v[n], ut, vt)


def fit_predict(F, idx, y, F_test, seeds=2):
    """LightGBM, 5 folds grouped by pair; returns out-of-fold and test probabilities."""
    total, count, test = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(F_test))
    for s in range(seeds):
        groups = np.random.default_rng(s).permutation(len(y))[idx]
        for k, h in GroupKFold(5).split(F, y[idx], groups):
            m = LGBMClassifier(n_estimators=500, learning_rate=.015, num_leaves=15, min_child_samples=30,
                               subsample=.8, subsample_freq=1, colsample_bytree=.4, reg_lambda=5,
                               verbose=-1, random_state=s, n_jobs=8).fit(F[k], y[idx][k])
            np.add.at(total, idx[h], m.predict_proba(F[h])[:, 1])
            np.add.at(count, idx[h], 1)
            test += m.predict_proba(F_test)[:, 1] / (5 * seeds)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan), test


def save_half(score, ut, vt, path):
    """Write a submission: self-pairs are edges, then the top half by score."""
    score = score.copy()
    score[ut == vt] = 9
    pred = np.zeros(len(score), int)
    pred[np.argsort(-score, kind='stable')[:len(score) // 2]] = 1
    pd.DataFrame({'ID': np.arange(len(pred)), 'Predicted': pred}).to_csv(path, index=False)
