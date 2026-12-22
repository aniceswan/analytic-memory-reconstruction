"""Whitened gradient descent against the capacity limit: direct float64 memory, d = 196, D = 512 (n* = 316), new draws of photos and map.
python3 cap.py <n> <seed> <public|random> <budget_s>"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("T", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
n, seed, init, budget = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]); sys.argv = sys.argv[:1]
import numpy as np, torch; torch.set_num_threads(int(os.environ.get("T", "2"))); torch.set_default_dtype(torch.float64)
from run import data, featmap
X, y, Xt, *_ = data(pool=True); G, c = featmap(196, 512, seed=200 + seed); r = np.random.default_rng(300 + seed); ph = r.choice(60000, n, replace=False)
if os.environ.get("PAPER"): G, c = featmap(196, 512, seed=5); ph = np.random.default_rng(1000 + n).choice(60000, n, replace=False)     # the draw of run.py phase2
Phi = np.maximum(X[ph] @ G + c, 0); w, V = np.linalg.eigh(Phi.T @ Phi); w, V = w[-n:], V[:, -n:]; dead = int((Phi.max(0) == 0).sum())
start = Xt[r.choice(len(Xt), n, replace=False)] if init == "public" else r.standard_normal((n, 196))
Gt, ct, Vt, wt = (torch.tensor(a) for a in (G, c, V, w)); Z = torch.tensor(start.copy(), requires_grad=True); lr = .02; opt = torch.optim.Adam([Z], lr=lr); t0 = time.time(); k = 0; I = torch.eye(n)
while (t := time.time() - t0) < budget:
    for g in opt.param_groups: g["lr"] = lr * .5 * (1 + np.cos(np.pi * t / budget)) + 1e-6
    H = torch.relu(Z @ Gt + ct); a = H @ Vt; M = a / wt.sqrt(); l = (M @ M.T - I).pow(2).sum() / n + (H.pow(2).sum() - a.pow(2).sum()) / H.pow(2).sum()
    opt.zero_grad(); l.backward(); opt.step(); k += 1
F = Z.detach().numpy(); e = np.linalg.norm(F[:, None] - X[ph][None], axis=2) / np.linalg.norm(X[ph], axis=1); b = e.min(1)
row = dict(n=n, seed=seed, init=init, dead=dead, iters=k, seconds=budget, loss=float(l.detach()), below_1pct=len(set(e.argmin(1)[b < .01].tolist())), below_10pct=len(set(e.argmin(1)[b < .1].tolist())), median_err=float(np.median(b)))
json.dump(row, open(f"cap_n{n}_s{seed}_{init}{'_paper' if os.environ.get('PAPER') else ''}.json", "w")); print({q: (float('%.2g' % v) if isinstance(v, float) else v) for q, v in row.items()}, flush=True)
