"""par32.py <mem npz> <workers> <budget> <seed> [known]: whitened attack on a memory of mem.py whose R0 and R1 were stored in float32"""
import os, sys, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np, whitened_peel
if __name__ == "__main__":
    m, wk, bud, sd = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); known = len(sys.argv) > 5; z = np.load(m, allow_pickle=False); E, ph, G = z["E"], z["ph"], z["G"]
    R0, R1 = (z[k].astype(np.float32).astype(float) for k in ("R0", "R1")); R0, R1 = (R0 + R0.T) / 2, (R1 + R1.T) / 2
    F, st = whitened_peel.peel(R0, R1, G, workers=wk, budget=bud, seed=sd, known_n=len(ph) if known else None, log=50)
    nn = ((F ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None] - 2 * F @ E.T).argmin(1); ok = len(set(nn[np.isin(nn, ph)].tolist())); e = np.linalg.norm(F - E[nn], axis=1) / np.linalg.norm(E[nn], axis=1)
    row = dict(memory=os.path.basename(m), precision="float32", gamma=10.0, n=len(ph), seed=sd, known_n=known, correct=ok, wrong=len(F) - ok, median_err=float(np.median(e)), max_err=float(e.max()), **st)
    json.dump(row, open(f"float32_{os.path.basename(m)[:-4]}_s{sd}{'_known' if known else ''}.json", "w")); print(json.dumps(row), flush=True)
