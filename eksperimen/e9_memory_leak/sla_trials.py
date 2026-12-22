"""More single SLA trials per point of Fig. 4b: python3 sla_trials.py <n> <vertex|public> <trials> <workers> <budget_s> [phases=5]
Trials are spread over several random phases, not one, and get a Wilson 95 % interval."""
import sys, os, json, time
import multiprocessing as mp
import numpy as np
from run import data, featmap
from attack import features, subspace, lp_vertex, sla, pals
n, kind, K, workers, budget = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); phases = int(sys.argv[6]) if len(sys.argv) > 6 else 5
X, _, Xt, *_ = data(pool=True); G, c = featmap(196, 512, seed=5); PH = []
for p in range(phases):
    ph = np.random.default_rng(7000 + 100 * n + p).choice(len(X), n, replace=False); F = features(X[ph], G, c); PH.append((ph, subspace(F.T @ F)[0]))
def one(j):
    ph, V = PH[j % phases]; r = np.random.default_rng([n, j]); t = time.time()
    if kind == "public": P0 = (Xt[r.integers(len(Xt))] @ G + c) > 0
    else:
        a = lp_vertex(V, r); P0 = (V @ a) > 0 if a is not None else r.random(512) < .5
    x, w, f, _ = sla(~P0, V, G, c)
    if x is None or f > 1e-6: return j, "failed", time.time() - t
    x, _, res, _ = pals(w > 1e-9 * w.max(), V, G, c, iters=5)
    if res > 1e-8: return j, "failed", time.time() - t
    e = np.linalg.norm(X[ph] - x, axis=1) / np.linalg.norm(X[ph], axis=1); return j, "true" if e.min() < 1e-6 else "wrong", time.time() - t
t0 = time.time(); out = []
with mp.get_context("fork").Pool(workers) as pool:
    it = pool.imap(one, range(K))                       # in order, so stopping early does not favour fast (easy) trials
    for _ in range(K):
        try: out.append(it.next(timeout=max(1, budget - (time.time() - t0))))
        except mp.TimeoutError: break
    pool.terminate()
m = len(out); k = sum(o[1] == "true" for o in out); z = 1.96; ph_ = k / m if m else 0
cen, half = (ph_ + z * z / 2 / m) / (1 + z * z / m), z * np.sqrt(ph_ * (1 - ph_) / m + z * z / 4 / m / m) / (1 + z * z / m)
row = dict(n=n, init=kind, trials=m, asked=K, true=k, wrong=sum(o[1] == "wrong" for o in out), rate=ph_, ci95=[float(cen - half), float(cen + half)], phases=phases, trial_seconds=float(np.mean([o[2] for o in out])), seconds=round(time.time() - t0, 1))
H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{H}/replication", exist_ok=True); json.dump(row, open(f"{H}/replication/sla_{kind}_n{n}.json", "w"), indent=1); print(json.dumps(row), flush=True)
