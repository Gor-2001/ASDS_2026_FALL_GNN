"""Step 9 pair features. Two changes compared with link_features.py:

1. Every feature ignores the pair it describes. A listed pair and a random unlisted pair are
   then comparable, so unlisted pairs can be used as extra training examples.
2. All real edges are listed in train.txt or test.txt, so every unlisted pair is a known
   non-edge. This gives millions of additional negatives.
"""
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import link_features as lf
from link_features import dense, spectral, pagerank_matrix

FIRST_SOFT_COLUMN = 18      # from here on, columns can change with the soft-edge weights


def pagerank_without_pair(P, d, a, b, own, alpha=.85):
    """Personalised PageRank a->b and b->a after deleting the pair's own link.

    Deleting a link changes two rows of the transition matrix, so the exact new values
    follow from the Woodbury identity without inverting the matrix again.
    """
    Q = P.astype(np.float64) / (1 - alpha)
    same = lambda i, j: (i == j) * 1.
    positive = lambda x: np.maximum(x, 1e-9)

    def delta(i, o, x):                                     # change of row i (loses link to o)
        TQ = (Q[i, x] - same(i, x)) / alpha
        left = d[i] - own
        return np.where(left > 1e-6, (d[i] * TQ - own * Q[o, x]) / positive(left), 0) - TQ

    a11, a12 = 1 - alpha * delta(a, b, a), -alpha * delta(a, b, b)
    a21, a22 = -alpha * delta(b, a, a), 1 - alpha * delta(b, a, b)
    det = a11 * a22 - a12 * a21

    def entry(i, x):
        r1, r2 = delta(a, b, x), delta(b, a, x)
        s1, s2 = (a22 * r1 - a12 * r2) / det, (a11 * r2 - a21 * r1) / det
        return .15 * (Q[i, x] + alpha * (Q[i, a] * s1 + Q[i, b] * s2))

    clean = lambda e: np.where(np.abs(e) < 1e-7, 0, np.round(e, 8))     # numerical noise -> 0
    return clean(entry(a, b)), clean(entry(b, a))


def pair_features(pa, pb, ua, ub, uw, na, nb, a, b, listed):
    """Features of the pairs (a, b).

    (pa, pb) known edges; (ua, ub, uw) unlabeled pairs and weights; (na, nb) known non-edges;
    listed is 1 for pairs that are among the unlabeled ones and 0 for unlisted pairs.
    """
    N, X, Z = lf.N, lf.X, lf.Z
    f = []

    def min_max(x, z):
        f.extend([np.minimum(x, z), np.maximum(x, z)])

    A = dense(pa, pb, np.ones(len(pa), np.float32))                                     # known edges
    W = dense(np.r_[pa, ua], np.r_[pb, ub], np.r_[np.ones(len(pa)), uw].astype(np.float32))  # + soft
    U = dense(ua, ub, np.ones(len(ua), np.float32))                                     # unlabeled
    G = nx.from_scipy_sparse_array(sp.csr_matrix(A))
    core = np.array([c for _, c in sorted(nx.core_number(G).items())])
    f.append(np.minimum(shortest_path(sp.csr_matrix(A), unweighted=True, directed=False), 20)[a, b])
    count = lambda p, q: np.bincount(np.r_[p, q], minlength=N) * 1.
    n_unl, n_neg = count(ua, ub), count(na, nb)

    for M in (A, W):
        d = M.sum(1).astype(np.float64)
        own = M[a, b].astype(np.float64)
        di, dj = d[a] - own, d[b] - own
        M2 = M @ M
        cn = M2[a, b]                                                                   # common neighbours
        aa = ((M[a] * (1 / np.log(d + 2)).astype(np.float32)) * M[b]).sum(1)            # Adamic-Adar
        ra = ((M[a] / np.maximum(d, 1e-6).astype(np.float32)) * M[b]).sum(1)            # resource allocation
        d2 = (M * M).sum(1).astype(np.float64)
        paths3 = np.round((M2[a] * M[b]).sum(1) - own * (d2[a] + d2[b] - own ** 2), 3)  # paths of length 3
        min_max(di, dj)
        f.extend([di * dj, cn, cn / np.maximum(di + dj - cn, 1e-6), aa, ra,
                  paths3, paths3 / np.maximum(di * dj, 1e-6)])
        T = M / np.maximum(d, 1e-6).astype(np.float32)[:, None]
        ab, ba = pagerank_without_pair(pagerank_matrix(T), d, a, b, own)
        f.append(ab + ba)
        min_max(ab, ba)
        KA = ((M[a] @ Z) - own[:, None] * Z[b]) / np.maximum(di, 1e-6)[:, None]         # neighbours' keywords
        KB = ((M[b] @ Z) - own[:, None] * Z[a]) / np.maximum(dj, 1e-6)[:, None]
        f.extend([np.maximum((Z[a] * KB).sum(1), (Z[b] * KA).sum(1)), (KA * KB).sum(1)])
        if M is A:
            E, En = spectral(M, d.astype(np.float32))
            f.extend([(En[a] * En[b]).sum(1), (E[a] * E[b]).sum(1)])

    min_max(core[a], core[b])
    min_max(n_unl[a] - listed, n_unl[b] - listed)
    min_max(n_neg[a], n_neg[b])
    f.append((U[a] * U[b]).sum(1))
    f.append((A[a] * U[b]).sum(1) + (U[a] * A[b]).sum(1))
    s = X.sum(1)
    f.extend([(X[a] * X[b]).sum(1), (Z[a] * Z[b]).sum(1), s[a] + s[b], np.abs(s[a] - s[b]), (a == b) * 1.])
    return np.column_stack(f).astype(np.float32)


def listed_mask(u, v, ut, vt):
    """Symmetric matrix that is True for every pair in train.txt or test.txt."""
    M = np.zeros((lf.N, lf.N), bool)
    M[np.r_[u, ut], np.r_[v, vt]] = 1
    return M | M.T


def sample_unlisted(mask, m, rng):
    """m random unlisted pairs (known non-edges)."""
    a, b = rng.integers(lf.N, size=3 * m), rng.integers(lf.N, size=3 * m)
    k = (a != b) & ~mask[a, b]
    return a[k][:m], b[k][:m]


def build_unlisted(u, v, y, ut, vt, splits, q, qt, rng, n_extra=2000, n_eval=8000):
    """Training rows (hidden train pairs + unlisted pairs) and rows for test + unlisted pairs.

    idx is the train pair behind each training row, or -1 for unlisted pairs.
    """
    mask = listed_mask(u, v, ut, vt)

    def rows(hidden, a, b, listed):
        known = np.ones(len(y), bool)
        known[hidden] = False
        p, n = known & (y == 1), known & (y == 0)
        return pair_features(u[p], v[p], np.r_[u[hidden], ut], np.r_[v[hidden], vt], np.r_[q[hidden], qt],
                             u[n], v[n], a, b, listed)

    F, idx, labels = [], [], []
    for h in splits:
        ea, eb = sample_unlisted(mask, n_extra, rng)
        F.append(rows(h, np.r_[u[h], ea], np.r_[v[h], eb], np.r_[np.ones(len(h)), np.zeros(n_extra)]))
        idx.append(np.r_[h, -np.ones(n_extra, int)])
        labels.append(np.r_[y[h], np.zeros(n_extra)])
    ea, eb = sample_unlisted(mask, n_eval, rng)
    F_test = rows(np.array([], int), np.r_[ut, ea], np.r_[vt, eb], np.r_[np.ones(len(ut)), np.zeros(n_eval)])
    return np.vstack(F), np.concatenate(idx), np.concatenate(labels), F_test
