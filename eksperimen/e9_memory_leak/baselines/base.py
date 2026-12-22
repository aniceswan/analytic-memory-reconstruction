"""Do standard methods already solve the problem? Direct memory C = Phi'Phi (d = 784, D = 4096), n known to every baseline.
python3 base.py <method> <n> <seed> <budget_s>   methods: eig, snmf, ica, gd_random, gd_public, lbfgs_public, lbfgs_random, peel
Score per candidate feature vector h: relative error to its closest private phi after the best rescaling, and whether its
nearest neighbour (cosine) among the features of all 60,000 training images is a private image."""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch; torch.set_num_threads(3); torch.set_default_dtype(torch.float64)
m, n, seed, budget = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); sys.argv = sys.argv[:1]
from run import data, featmap
X, y, Xt, *_ = data(); G, c = featmap(784, 4096, int(os.environ.get("GSEED", 0))); r = np.random.default_rng(1000 + seed)
ph = r.choice(len(X), n, replace=False); Phi = np.maximum(X[ph] @ G + c, 0); C = Phi.T @ Phi
w, V = np.linalg.eigh(C); w, V = w[-n:], V[:, -n:]; B = (V * np.sqrt(w)).T; t0 = time.time(); info = {}     # C = B'B
if m == "eig": H = B * np.sign(B.sum(1, keepdims=True))
if m == "snmf":                                          # symmetric NMF, multiplicative updates in the reduced form
    H = np.abs(r.standard_normal((n, 4096))) * np.sqrt(np.trace(C) / n / 4096); k = 0; cn = np.linalg.norm(B @ B.T)
    while time.time() - t0 < budget:
        for _ in range(20): H *= .5 + .5 * np.maximum((H @ B.T) @ B, 0) / np.maximum((H @ H.T) @ H, 1e-300); k += 1
    info = dict(iters=k)
if m == "ica":
    from sklearn.decomposition import FastICA
    H = FastICA(n, whiten="unit-variance", max_iter=1000, tol=1e-6, random_state=seed).fit(B.T); A = H.components_ @ B; H = A * np.sign((A ** 3).sum(1, keepdims=True))
if m.startswith(("gd", "lbfgs")):                                   # match the memory by gradient descent on the inputs
    Gt, ct, Bt = torch.tensor(G), torch.tensor(c), torch.tensor(B); s = Xt[r.choice(len(Xt), n, replace=False)] if m.endswith("public") else r.standard_normal((n, 784)) * X.std()
    Z = torch.tensor(s.copy(), requires_grad=True); cn = float((Bt @ Bt.T).pow(2).sum()); k = 0; opt = torch.optim.Adam([Z], lr=.05)
    def loss(): h = torch.relu(Z @ Gt + ct); return ((h @ h.T).pow(2).sum() - 2 * (h @ Bt.T).pow(2).sum() + cn) / cn
    if m.startswith("lbfgs"):
        opt = torch.optim.LBFGS([Z], lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
        def closure(): opt.zero_grad(); l = loss(); l.backward(); return l
        while time.time() - t0 < budget: l = float(opt.step(closure)); k += 1
    while time.time() - t0 < budget:
        for g in opt.param_groups: g["lr"] = .05 * .5 * (1 + np.cos(np.pi * min((time.time() - t0) / budget, 1))) + 1e-5
        opt.zero_grad(); l = loss(); l.backward(); opt.step(); k += 1
    H = torch.relu(Z @ Gt + ct).detach().numpy(); info = dict(iters=k)
if m == "peel":
    from attack import peel_hybrid
    F, st = peel_hybrid(C, G, c, rng=np.random.default_rng(seed), time_budget=budget); F = np.array(F); H = np.maximum(F.reshape(-1, 784) @ G + c, 0); info = dict(accepted=len(F))
sec = time.time() - t0; hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-300)
pn = Phi / np.linalg.norm(Phi, axis=1, keepdims=True); cos = np.clip(hn @ pn.T, -1, 1); err = np.sqrt(np.maximum(1 - cos.max(1) ** 2, 0))
best, arg = np.full(len(H), -2.), np.zeros(len(H), int)
for i in range(0, 60000, 5000):
    q = np.maximum(X[i:i + 5000] @ G + c, 0); s = hn @ (q / np.linalg.norm(q, axis=1, keepdims=True)).T; j = s.argmax(1); v = s.max(1); u = v > best; best[u] = v[u]; arg[u] = i + j[u]
row = dict(method=m, n=n, seed=seed, exact_1pct=len(set(cos.argmax(1)[err < .01].tolist())), reid=len(set(arg.tolist()) & set(ph.tolist())), median_err=float(np.median(err)),
           memory_mismatch=max(0.0, np.linalg.norm(H @ H.T) ** 2 - 2 * np.linalg.norm(H @ B.T) ** 2 + np.linalg.norm(B @ B.T) ** 2) ** .5 / np.linalg.norm(B @ B.T) if m != "ica" else None, seconds=round(sec, 1), **info)
json.dump(row, open(f"{os.path.dirname(os.path.abspath(__file__))}/{m}_n{n}_s{seed}.json", "w")); print(json.dumps(row), flush=True)
