"""Step 9 graph neural network.

Messages pass separately over known edges (A) and unlabeled pairs (U). The keywords are not
used: they caused overfitting (held-out AUC 0.877 with keywords, 0.899 without). Node inputs
are degrees only, and the decoder also sees how many short walks connect the two actors.

Training imitates the competition: at each step we hide edges whose removal keeps the graph
connected, add the same number of fresh non-edges, and learn to tell them apart.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import link_features as lf
from link_features import removable_edges

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def tensor(x):
    return torch.as_tensor(np.asarray(x), device=device)


def graph(a, b, N):
    """Undirected edge list, symmetric normalisation weights and degrees."""
    k = a != b
    a, b = a[k], b[k]
    i = torch.stack([torch.cat([a, b]), torch.cat([b, a])])
    d = torch.bincount(i[0], minlength=N).float()
    return i, (d[i[0]] * d[i[1]]).clamp(min=1).pow(-.5), d


def sum_neighbours(g, H):
    i, w, _ = g
    return torch.zeros_like(H).index_add_(0, i[0], H[i[1]] * w[:, None])


def mean_neighbours(g, H):
    i, _, d = g
    return torch.zeros_like(H).index_add_(0, i[0], H[i[1]]) / d.clamp(min=1)[:, None]


def walk_features(gA, gU, a, b, N, max_len=3):
    """Walks a->b of length 2..max_len for every sequence of A/U links, normalised and raw."""
    out, column = [], torch.arange(len(a), device=device)
    for normalised in (True, False):
        S = [torch.sparse_coo_tensor(i, w if normalised else torch.ones_like(w), (N, N)).coalesce().to_sparse_csr()
             for i, w, _ in (gA, gU)]
        start = torch.zeros(N, len(a), device=device)
        start[a, column] = 1
        current, walks = [((), start)], {}
        for length in range(1, max_len + 1):
            following = []
            for seq, R in current:
                for r in (0, 1):
                    R2 = S[r] @ R
                    walks[seq + (r,)] = R2[b, column]
                    if length < max_len:
                        following.append((seq + (r,), R2))
            current = following
        for s in walks:
            if len(s) > 1 and s <= s[::-1]:                 # merge a sequence with its reverse
                w = walks[s] + walks[s[::-1]] if s != s[::-1] else walks[s]
                out.append(torch.log1p(w * (20 if normalised else 1)))
    return torch.stack(out, 1)


class RelationalGNN(nn.Module):
    def __init__(self, h, layers, dropout, n_walk):
        super().__init__()
        self.inp, self.p = nn.Linear(6, h), dropout
        self.layers = nn.ModuleList([nn.ModuleList([nn.Linear(h, h)] + [nn.Linear(h, h, bias=False) for _ in range(4)])
                                     for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(layers)])
        k = h * (layers + 1)
        self.walk_norm = nn.BatchNorm1d(n_walk)
        self.dec = nn.Sequential(nn.Linear(2 * k + 3 + n_walk, h), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.out = nn.Linear(k, k)

    def forward(self, gA, gU, a, b, walks):
        dA, dU = torch.log1p(gA[2]), torch.log1p(gU[2])
        H = torch.relu(self.inp(torch.stack([dA, dU, (gA[2] == 1).float(), (gU[2] <= 1).float(),
                                             torch.sqrt(gA[2]), torch.sqrt(gU[2])], 1)))
        states = [H]
        for (own, sumA, sumU, meanA, meanU), norm in zip(self.layers, self.norms):
            D = F.dropout(H, self.p, self.training)
            H = H + torch.relu(norm(own(D) + sumA(sum_neighbours(gA, D)) + sumU(sum_neighbours(gU, D))
                                    + meanA(mean_neighbours(gA, D)) + meanU(mean_neighbours(gU, D))))
            states.append(H)
        E = self.out(torch.cat(states, 1))
        x, z = E[a], E[b]
        degrees = torch.stack([dA[a] + dA[b], (dA[a] - dA[b]).abs(), dU[a] + dU[b]], 1)
        return self.dec(torch.cat([x * z, x + z, degrees, self.walk_norm(walks)], 1)).squeeze(1)


def gnn_scores(pa, pb, ut, vt, mask, seed, steps=400, hide=.12, h=128, layers=3, dropout=.5, lr=5e-3, wd=1e-3):
    """Train on known edges (pa, pb) and unlabeled pairs (ut, vt); returns a score per test pair."""
    torch.manual_seed(seed)
    rng, N = np.random.default_rng(seed), lf.N
    k = int(hide * len(pa))
    hidden_sets = [removable_edges(pa, pb, k, rng) for _ in range(40)]

    def inputs(p1, p2, u1, u2, a, b):
        gA, gU, a, b = graph(tensor(p1), tensor(p2), N), graph(tensor(u1), tensor(u2), N), tensor(a), tensor(b)
        return gA, gU, a, b, walk_features(gA, gU, a, b, N)

    n_walk = inputs(pa, pb, ut, vt, ut[:4], vt[:4])[4].shape[1]
    model = RelationalGNN(h, layers, dropout, n_walk).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(steps):
        r = hidden_sets[rng.integers(40)]
        keep = np.ones(len(pa), bool)
        keep[r] = False
        a, b = rng.integers(N, size=3 * k), rng.integers(N, size=3 * k)
        ok = (a != b) & ~mask[a, b]
        a, b = a[ok][:len(r)], b[ok][:len(r)]
        x, z = np.r_[pa[r], a], np.r_[pb[r], b]
        logits = model(*inputs(pa[keep], pb[keep], np.r_[ut, x], np.r_[vt, z], x, z))
        loss = F.binary_cross_entropy_with_logits(logits, tensor(np.r_[np.ones(len(r)), np.zeros(len(a))]).float())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(*inputs(pa, pb, ut, vt, ut[i:i + 1500], vt[i:i + 1500])).cpu().numpy()
                               for i in range(0, len(ut), 1500)])
