"""Whoever holds a copy of one photo asks: was it in the upload? One client (or a sum over clients of 1000) in the STSA setting, float32.
Copies: exact, JPEG quality 95 / 75, brightness +5 %, one-pixel shift. Three scores, small = member: residual outside the span,
leverage (<= 1 for exact members), and the distance to the nearest private vector, which needs the vectors that the reconstruction returns
(shown for n <= 1000 in stsa_public.py; the true vectors stand in for them here).
Non-members: other X-rays of the same set, or CIFAR-100 test photos of the same ten classes. Identical images are removed first.
python3 -I real_member.py <pneu|chest|cifar> <n> <seed> <threads>"""
import sys, os, json, io; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
kind, n, seed, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = th
import numpy as np, scipy.linalg as sl, torch
from PIL import Image
from feats import B, cifar100, backbone, prep
torch.set_num_threads(int(th)); r = np.random.default_rng(seed); net = backbone("r18"); NON = 500
uniq = lambda x: np.sort(np.unique(x.reshape(len(x), -1), axis=0, return_index=True)[1])
if kind == "cifar":
    X, y = cifar100(); XT, yt = cifar100("test"); cl = r.choice(100, 10, replace=False); X, XT = X[np.isin(y, cl)], XT[np.isin(yt, cl)]; A = np.concatenate([X, XT]).transpose(0, 2, 3, 1)
    u = uniq(A); mem, non = u[u < len(X)], u[u >= len(X)]; mem, non = r.permutation(mem)[:n], r.permutation(non)[:NON]
else:
    A = np.load(dict(pneu=f"{B}/pneu/p64.npz", chest=f"{B}/chest/chestmnist_64.npz")[kind], allow_pickle=False)["train_images"]; A = A[r.permutation(len(A))[:n + 2 * NON]]
    u = r.permutation(uniq(A)); mem, non = u[:n], u[n:n + NON]
n = len(mem); assert len(non) == NON
def emb(x):
    x = np.repeat(x[:, None], 3, 1) if x.ndim == 3 else x.transpose(0, 3, 1, 2)
    with torch.no_grad(): return np.concatenate([net(prep(torch.from_numpy(b.copy()), "r18")).numpy() for b in np.array_split(x, max(1, len(x) // 100))]).astype(float)
def jpeg(q):
    def g(x):
        o = []
        for i in x: f = io.BytesIO(); Image.fromarray(i).save(f, "JPEG", quality=q); o.append(np.asarray(Image.open(f)))
        return np.array(o)
    return g
ops = dict(exact=lambda x: x, jpeg95=jpeg(95), jpeg75=jpeg(75), bright5=lambda x: np.clip(x * 1.05, 0, 255).astype(np.uint8), shift1=lambda x: np.concatenate([x[:, :, 1:], x[:, :, -1:]], 2))
P = np.random.default_rng(100 + seed).standard_normal((512, 5000)); G = np.zeros((5000, 5000), np.float32); E = emb(A[mem])
for c in np.array_split(np.arange(n), max(1, n // 1000)): p = np.maximum(E[c] @ P, 0).astype(np.float32); G += p.T @ p
G = G.astype(float); G = (G + G.T) / 2; lam, U = sl.eigh(G, driver="evd", overwrite_a=True); keep = lam > 2 * max(-lam[0], 1e-13 * lam[-1]); N = U[:, ~keep]; W = U / np.sqrt(np.maximum(lam, 0) + 1e-6 * lam[-1] / 5000)
def auc(a, b): v = np.concatenate([a, b]); k = np.empty(len(v)); k[np.argsort(v, kind="stable")] = np.arange(len(v)); return float(1 - (k[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b)))
def scores(e):
    F = np.maximum(e @ P, 0); D = np.maximum((e ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None] - 2 * e @ E.T, 0)
    return dict(span=np.linalg.norm(F @ N, axis=1) / np.linalg.norm(F, axis=1), leverage=((F @ W) ** 2).sum(1), nearest=np.sqrt(D.min(1)) / np.linalg.norm(e, axis=1)), D.argmin(1)
q = r.choice(n, 300, replace=False); row = dict(data=kind, n=n, seed=seed, rank=int(keep.sum()), members_tested=300, nonmembers=NON)
for k, f in ops.items():
    (a, ia), (b, _) = scores(emb(f(A[mem[q]]))), scores(emb(f(A[non])))
    row[k] = {s: dict(auc=round(auc(a[s], b[s]), 4), tpr_at_1pct_fpr=round(float((a[s] < np.sort(b[s])[NON // 100]).mean()), 3)) for s in a}; row[k]["nearest"]["is_the_original"] = round(float((ia == q).mean()), 3)
json.dump(row, open(f"{HERE}/real_member_{kind}_n{sys.argv[2]}_s{seed}.json", "w")); print(json.dumps(row), flush=True)
