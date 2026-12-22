"""Client upload of STSA (Guan et al., arXiv 2506.01327): G = sum phi phi^T, phi = ReLU(f P), P fixed and shared,
   ResNet-18 features (512-d), M = 5000. First case repeats the setting of their privacy test, 3 'apple' images of CIFAR-100;
   STSA does not say which three, so ours are drawn at random."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from threadpoolctl import threadpool_limits
from attack import subspace, subspace_weyl, lp_vertex, pals_hom, match
from feats import cifar100, B
case, n, classes, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
prec = sys.argv[5] if len(sys.argv) > 5 else "f64"; budget = float(sys.argv[6]) if len(sys.argv) > 6 else 3000
E = np.concatenate([np.load(f"{B}/emb_r18_{i}.npy") for i in range(4)]).astype(float); X, y = cifar100()
r = np.random.default_rng(seed)
cl = [0] if classes == 1 else r.choice(100, classes, replace=False)          # class 0 = apple
ph = np.concatenate([r.choice(np.where(y == k)[0], n // classes, replace=False) for k in cl])
M = 5000; P = np.random.default_rng(100 + seed).standard_normal((512, M))
Phi = np.maximum(E[ph] @ P, 0)
if prec == "f32":                                        # what a default PyTorch client would send
    p32 = Phi.astype(np.float32); G = (p32.T @ p32).astype(float); G = (G + G.T) / 2
else: G = Phi.T @ Phi
t = time.time(); rank, tol = "gap", 1e-6
if prec == "f32":                                        # rule of Section III-F: Weyl rank, tolerance from the noise floor
    lam = np.linalg.eigvalsh(G); fl = max(-lam.min(), 1e-13 * lam.max()); rank = "weyl"; tol = float(min(0.02, max(1e-6, 10 * fl / lam[lam > 3 * fl].min())))
def peel(V, L, rng, tol, budget, max_fail=60):
    """Algorithm 1 without the SLA branch: LP vertex -> pattern -> PALS -> span test -> deflate."""
    out, fails, lps, wrong_dir, t0 = [], 0, 0, 0, time.time(); ztol = max(1e-9, 1e3 * tol if prec == "f32" else 0)
    while V.shape[1] and fails < max_fail and time.time() - t0 < budget:
        rn = np.linalg.norm(V, axis=1); live = rn > (1e-4 if prec == "f32" else 1e-9) * rn.max()       # neurons that no remaining sample uses hold only rounding error
        a = np.ones(1) if V.shape[1] == 1 else lp_vertex(V[live], rng); lps += 1
        if a is None: fails += 1; continue
        w = V @ a; w = w if w.sum() > 0 else -w; w = np.where(live, w, 0)
        x, phi, res, _ = pals_hom(w > min(ztol, 1e-3) * w.max(), V, P, L)
        if not res < tol: fails += 1; wrong_dir += 1; continue
        be = V.T @ phi; l2, U = np.linalg.eigh(np.diag(L) - np.outer(be, be)); k = np.arange(len(l2)) != np.argmin(np.abs(l2))
        V, L = V @ U[:, k], l2[k]; out.append(x); fails = 0
    return out, dict(rank=0, lps=lps, rejected=wrong_dir, remaining_rank=V.shape[1])
V0, L0 = subspace_weyl(G) if rank == "weyl" else subspace(G); r0 = V0.shape[1]
with threadpool_limits(4):
    found, st = peel(V0, L0, np.random.default_rng(1), tol, budget)
st["rank"] = r0
err, idx = match(E[ph], found)
F = np.array(found); nn = np.array([]) if not len(F) else ((F**2).sum(1)[:, None] + (E**2).sum(1)[None] - 2 * F @ E.T).argmin(1)
row = dict(case=case, n=len(ph), classes=classes, seed=seed, d=512, M=M, precision=prec, tol=tol, rank=st["rank"], accepted=len(found), correct=int(len(set(nn.tolist()) & set(ph.tolist()))),
           max_err=float(err.max()) if len(err) else None, median_err=float(np.median(err)) if len(err) else None, seconds=round(time.time() - t, 1), left=st["remaining_rank"], lps=st["lps"], rejected=st["rejected"], wrong=int(len(found) - len(set(nn.tolist()) & set(ph.tolist()))))
np.savez(f"stsa_{case}.npz", ids=ph, found=F, reid=nn); json.dump(row, open(f"stsa_{case}.json", "w")); print(json.dumps(row), flush=True)
