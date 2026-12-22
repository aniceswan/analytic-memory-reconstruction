"""The ACIL authors' own code (github.com/ZHUANGHP/Analytic-continual-learning): RandomBuffer + RecursiveLinear, unmodified,
   buffer 8192, gamma 0.1, double. The attacker only reads .R before and after a phase and the buffer weights."""
import sys, os, json, time, importlib.util, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scipy.linalg import cho_factor, cho_solve, eigh
from attack import peel_lcp, match
from feats import cifar100, B
OFF = sys.argv[1]; case, D, gamma, mode, n, th = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
budget = float(sys.argv[8]) if len(sys.argv) > 8 else 3000
torch.set_num_threads(th)
def mod(name):
    s = importlib.util.spec_from_file_location(name, f"{OFF}/analytic/{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
E = np.load(f"{B}/emb_r32_0.npy").astype(float); X, y = cifar100()
torch.manual_seed(0); buf = mod("Buffer").RandomBuffer(64, D, dtype=torch.double); lin = mod("AnalyticLinear").RecursiveLinear(D, gamma, dtype=torch.double)
def fit(ids):
    for b in np.array_split(ids, max(1, len(ids) // 4096)):
        lin.fit(buf(torch.from_numpy(E[b])), torch.nn.functional.one_hot(torch.from_numpy(y[b]), 100))
r = np.random.default_rng(0); base = r.permutation(np.where(y < 50)[0])                 # B50: classes 0-49 first
cand = np.where((y == 50) | (y == 51))[0]                                              # 25 phases: 2 classes, 1000 images
ph = cand if n == 1000 else r.choice(cand, n, replace=False)
t0 = time.time(); fit(base); R0 = lin.R.numpy().copy(); fit(ph); R1 = lin.R.numpy().copy(); t_fit = time.time() - t0
W = buf.weight.numpy().T                                                                # 64 x D
R0 = (R0 + R0.T) / 2; R1 = (R1 + R1.T) / 2
C = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); C = (C + C.T) / 2
Ph = np.maximum(E[ph] @ W, 0); rel = float(np.linalg.norm(C - Ph.T @ Ph) / np.linalg.norm(Ph.T @ Ph))
lam, U = eigh(C); th_ = 3 * max(-lam.min(), 1e-13 * lam.max()); rk = int((lam > th_).sum())
row = dict(case=case, D=D, gamma=gamma, n=n, dA_rel_err=rel, weyl_rank=rk, fit_seconds=round(t_fit, 1))
# null-space membership over all 50,000 training images
for nm, k in (("weyl", rk), ("known_n", n)):
    V = U[:, -k:]; s = np.empty(len(E))
    for b in np.array_split(np.arange(len(E)), 25):
        F = np.maximum(E[b] @ W, 0); s[b] = np.sqrt(np.maximum(1 - ((F @ V) ** 2).sum(1) / (F ** 2).sum(1), 0))
    top = np.argsort(s)[:n]; nonm = np.setdiff1d(np.arange(len(E)), ph)
    same = np.setdiff1d(cand, ph)
    row[f"members_in_top_n_{nm}"] = int(np.isin(top, ph).sum()); row[f"worst_member_{nm}"] = float(s[ph].max()); row[f"best_nonmember_{nm}"] = float(s[nonm].min())
print(json.dumps(row), flush=True); json.dump(row, open(f"acil_{case}.json", "w"))
if mode == "attack":
    t = time.time(); eta = th_ / 3 / lam[-rk]; tol = float(min(0.02, max(1e-8, 10 * eta)))
    found, st = peel_lcp(C, W, None, rng=np.random.default_rng(1), rank="weyl", time_budget=budget, max_fail=60, f_tol=max(1e-6, tol), span_tol=tol, cert_tol=max(1e-8, tol))
    err, idx = match(E[ph], found); F = np.array(found)
    nn = [] if not len(F) else ((F**2).sum(1)[:, None] + (E**2).sum(1)[None] - 2 * F @ E.T).argmin(1).tolist()
    row.update(tol=tol, accepted=len(found), correct=len(set(nn) & set(ph.tolist())), median_err=float(np.median(err)) if len(err) else None, max_err=float(err.max()) if len(err) else None, left=st["remaining_rank"], attack_seconds=round(time.time() - t, 1))
    np.savez(f"acil_{case}.npz", ids=ph, found=F, reid=np.array(nn)); print(json.dumps(row), flush=True); json.dump(row, open(f"acil_{case}.json", "w"))
