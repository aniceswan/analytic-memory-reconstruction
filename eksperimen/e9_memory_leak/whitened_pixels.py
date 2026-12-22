"""The pixel-space ACIL memory of run.py acil (30,000 images, then 100 private ones) attacked with whitened_peel.py.
The feature map has a bias, phi(x) = ReLU(G'x + c), so the attack looks for (x, 1) with [G; c].
python3 whitened_pixels.py <float32|float64> <workers> <budget_s> <seed>"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
prec, workers, budget, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); sys.argv = sys.argv[:1]
from run import data, featmap, gram, GAMMA
from whitened_peel import peel

if __name__ == "__main__":
    X, y, *_ = data(); G, c = featmap(784, 4096); rng = np.random.default_rng(7)
    ph = np.concatenate([rng.choice(np.where(y == k)[0], 20, replace=False) for k in range(5, 10)])
    A0, dA, I = gram(X[y < 5], G, c), gram(X[ph], G, c), np.eye(4096)
    R0, R1 = (np.linalg.inv(A + GAMMA * I).astype(prec).astype(float) for A in (A0, A0 + dA)); R0, R1 = (R0 + R0.T) / 2, (R1 + R1.T) / 2
    print("memories ready", flush=True)
    Z, st = peel(R0, R1, np.vstack([G, c]), workers=workers, budget=budget, seed=seed, log=10)
    if len(Z):
        F = Z[:, :-1] / Z[:, -1:]; D = (F ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * F @ X.T; nn = D.argmin(1)
        e = np.linalg.norm(F - X[nn], axis=1) / np.linalg.norm(X[nn], axis=1); good = np.isin(nn, ph) & (e < 1e-2); ok = len(set(nn[good].tolist()))
        st.update(accepted=len(F), correct=ok, wrong=len(F) - ok, median_err=float(np.median(e)), max_err=float(e.max()), last_coordinate_max_dev=float(np.abs(Z[:, -1] - 1).max()))
    row = dict(case=f"pixels_{prec}", n=100, n_base=int((y < 5).sum()), gamma=GAMMA, precision=prec, seed=seed, **st)
    json.dump(row, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replication", f"whitened_pixels_{prec}_s{seed}.json"), "w")); print(json.dumps(row), flush=True)
