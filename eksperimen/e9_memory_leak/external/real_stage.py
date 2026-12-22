"""STSA's default stage under secure aggregation: ten classes, all 500 training photos of each, split over 5 clients; the
server sees only the float32 sum (n = 5000 = M). Can it tell members from OTHER photos of the same ten classes (the CIFAR-100
test photos)? Also with changed copies: JPEG quality 75 and one-pixel shift. python3 real_stage.py <seed> <threads>"""
import sys, os, json, io
seed, th = int(sys.argv[1]), sys.argv[2]; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = th
import numpy as np, scipy.linalg as sl, torch
from PIL import Image
from feats import B, cifar100, backbone, prep
torch.set_num_threads(int(th)); E = np.concatenate([np.load(f"{B}/emb_r18_{i}.npy", allow_pickle=False) for i in range(4)]).astype(float)
X, y = cifar100(); XT, yt = cifar100("test"); r = np.random.default_rng(seed); cl = r.choice(100, 10, replace=False)
ids = r.permutation(np.where(np.isin(y, cl))[0]); tid = np.where(np.isin(yt, cl))[0]; net = backbone("r18")
def emb(x):
    with torch.no_grad(): return np.concatenate([net(prep(torch.from_numpy(x[b].copy()), "r18")).numpy() for b in np.array_split(np.arange(len(x)), max(1, len(x) // 100))]).astype(float)
def jpeg(x):
    o = []
    for i in x: f = io.BytesIO(); Image.fromarray(i.transpose(1, 2, 0)).save(f, "JPEG", quality=75); o.append(np.asarray(Image.open(f)).transpose(2, 0, 1))
    return np.array(o)
shift = lambda x: np.concatenate([x[..., 1:], x[..., -1:]], -1)
P = np.random.default_rng(100 + seed).standard_normal((512, 5000)); G = np.zeros((5000, 5000), np.float32)
for c in np.array_split(ids, 5): p = np.maximum(E[c] @ P, 0).astype(np.float32); G += p.T @ p
G = G.astype(float); G = (G + G.T) / 2; dead = int((np.diag(G) == 0).sum()); lam, U = sl.eigh(G, driver="evd", overwrite_a=True)
keep = lam > 2 * max(-lam[0], 1e-13 * lam[-1]); N = U[:, ~keep]; W = U / np.sqrt(np.maximum(lam, 0) + 1e-6 * lam[-1] / 5000)
def score(F):                                             # residual outside the span, and leverage phi' (G + eps I)^-1 phi (members <= 1)
    F = np.maximum(F @ P, 0); return np.linalg.norm(F @ N, axis=1) / np.linalg.norm(F, axis=1), ((F @ W) ** 2).sum(1)
def auc(a, b): v = np.concatenate([a, b]); k = np.empty(len(v)); k[np.argsort(v, kind="stable")] = np.arange(len(v)); return float(1 - (k[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b)))
q = ids[:500]; rows = dict(seed=seed, n=len(ids), nonmembers=len(tid), rank=int(keep.sum()), dead_neurons=dead)
for name, a, b in (("exact", E[ids], emb(XT[tid])), ("jpeg75", emb(jpeg(X[q])), emb(jpeg(XT[tid]))), ("shift1", emb(shift(X[q])), emb(shift(XT[tid])))):
    (a1, a2), (b1, b2) = score(a), score(b); t = np.sort(b2)[len(b2) // 100]
    rows[name] = dict(auc_span=auc(a1, b1), auc_leverage=auc(a2, b2), tpr_at_1pct_fpr=float((a2 < t).mean()), member_max=float(a2.max()), nonmember_median=float(np.median(b2)))
json.dump(rows, open(f"real_stage_s{seed}.json", "w")); print(json.dumps(rows), flush=True)
