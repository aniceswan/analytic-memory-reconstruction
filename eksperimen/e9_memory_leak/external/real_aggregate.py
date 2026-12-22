"""Secure aggregation: the server sees only the sum of k client uploads of 1000 photos (CIFAR-100, STSA setting, float32).
Two membership tests for all 50,000 training photos: the residual of ReLU(P'f) outside the span of the summed matrix, and the
leverage phi' (G + eps I)^-1 phi, which is at most 1 for a member even when n > M. Photos identical to a member are left out.
python3 -I real_aggregate.py <clients> <threads>"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
k, th = int(sys.argv[1]), sys.argv[2]; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = th
import numpy as np, scipy.linalg as sl
from feats import B, cifar100
E = np.concatenate([np.load(f"{B}/emb_r18_{i}.npy", allow_pickle=False) for i in range(4)]).astype(float)
P = np.random.default_rng(7).standard_normal((512, 5000)); ids = np.random.default_rng(5).permutation(50000)[:1000 * k]
G = np.zeros((5000, 5000), np.float32)
for j in range(k): p = np.maximum(E[ids[1000 * j:1000 * (j + 1)]] @ P, 0).astype(np.float32); G += p.T @ p
G = G.astype(float); G = (G + G.T) / 2; lam, U = sl.eigh(G, driver="evd", overwrite_a=True)
th0 = max(-lam[0], 1e-13 * lam[-1]); keep = lam > 2 * th0; r = int(keep.sum()); N = U[:, ~keep]; W = U / np.sqrt(np.maximum(lam, 0) + 1e-6 * lam[-1] / 5000); s, h = np.zeros(50000), np.zeros(50000)
for b in np.array_split(np.arange(50000), 25): F = np.maximum(E[b] @ P, 0); s[b] = np.linalg.norm(F @ N, axis=1) / np.linalg.norm(F, axis=1); h[b] = ((F @ W) ** 2).sum(1)
X, _ = cifar100(); g = np.unique(X.reshape(50000, -1), axis=0, return_inverse=True)[1].ravel(); m = np.zeros(50000, bool); m[ids] = True; o = ~m & ~np.isin(g, g[ids])
def auc(a, b): v = np.concatenate([a, b]); q = np.empty(len(v)); q[np.argsort(v, kind="stable")] = np.arange(len(v)); return float(1 - (q[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b)))
tpr = lambda v: float((v[m] < np.sort(v[o])[int(o.sum()) // 1000]).mean())
row = dict(clients=k, n=1000 * k, rank=r, null_dim=5000 - r, capacity=4488, nonmembers=int(o.sum()), identical_left_out=int((~m & ~o).sum()), identical_pairs_inside=1000 * k - len(set(g[ids].tolist())),
           auc_span=auc(s[m], s[o]) if r < 5000 else None, auc_leverage=auc(h[m], h[o]), tpr_leverage_at_0p1pct_fpr=tpr(h), member_max=float(s[m].max()), nonmember_min=float(s[o].min()), leverage_member_max=float(h[m].max()), leverage_nonmember_min=float(h[o].min()), leverage_nonmember_median=float(np.median(h[o])))
json.dump(row, open(f"real_aggregate_{k}.json", "w")); print(json.dumps(row), flush=True)
