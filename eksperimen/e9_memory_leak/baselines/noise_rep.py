"""Section V-E repeated over independent draws: private photos (n = 50), feature map and noise are all redrawn (d = 196, D = 512).
Accuracy of the ridge classifier with gamma tuned on a validation split, and the null-space membership test when n is known.
python3 noise_rep.py <draws>"""
import os, sys, json
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K = int(sys.argv[1]); sys.argv = sys.argv[:1]
import numpy as np
from scipy.stats import rankdata
from run import data, featmap, gram, GAMMA
from attack import features
X, y, Xt, yt, *_ = data(pool=True); Y = np.eye(10)[y]; rows = []
for s in range(K):
    r = np.random.default_rng(500 + s); G, c = featmap(196, 512, seed=100 + s); ph = r.choice(60000, 50, replace=False)
    F = features(X, G, c).astype(np.float32); Ft = features(Xt, G, c); sb = float(np.median((F[ph].astype(float) ** 2).sum(1)))
    A = F[:55000].astype(float); Ctr, Q = A.T @ A, A.T @ Y[:55000]; P = F[ph].astype(float); P = features(X[ph], G, c); C = P.T @ P; fn = np.linalg.norm(F, axis=1); mem = np.isin(np.arange(60000), ph)
    N = r.standard_normal((512, 512)); N = (N + N.T) / 2 ** .5
    for sig in (0, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1):
        E = sig * sb * N; nE = np.abs(np.linalg.eigvalsh(E)).max(); best = max(((lambda W: (float(((F[55000:] @ W).argmax(1) == y[55000:]).mean()), g, W))(np.linalg.solve(Ctr + E + g * np.eye(512), Q)) for g in sorted({GAMMA} | {k * nE for k in (1, 3, 10, 30) if nE > 0})), key=lambda t: t[0])
        w, V = np.linalg.eigh(C + E); weyl = int((w > 3 * abs(w[0])).sum()) if sig else 50; V = V[:, -50:]; res = np.sqrt(np.maximum(fn ** 2 - ((F @ V) ** 2).sum(1), 0)) / fn; k = rankdata(res)
        rows.append(dict(draw=s, sigma=sig, acc=float(((Ft @ best[2]).argmax(1) == yt).mean()), weyl_rank=weyl, members_top50=int(mem[np.argsort(res)[:50]].sum()), auc=float(1 - (k[mem].sum() - 50 * 51 / 2) / (50 * 59950))))
    print("draw", s, flush=True)
json.dump(rows, open("noise_repeat.json", "w"))
for sig in sorted({q["sigma"] for q in rows}):
    q = [t for t in rows if t["sigma"] == sig]; f = lambda k: np.array([t[k] for t in q], float)
    print(f"sigma {sig:g}: acc {100*f('acc').mean():.2f} ± {100*f('acc').std(ddof=1):.2f} | weyl {f('weyl_rank').min():.0f}-{f('weyl_rank').max():.0f} | members {f('members_top50').mean():.1f} [{f('members_top50').min():.0f}-{f('members_top50').max():.0f}] | AUC {f('auc').mean():.3f} [{f('auc').min():.3f}-{f('auc').max():.3f}]")
base = {t["draw"]: t["acc"] for t in rows if t["sigma"] == 0}
print("selisih akurasi terhadap tanpa noise (poin):", {s: round(100 * float(np.mean([t["acc"] - base[t["draw"]] for t in rows if t["sigma"] == s])), 2) for s in (1e-4, 1e-3, 1e-2, 1e-1, 1)})
