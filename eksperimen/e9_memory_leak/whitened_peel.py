"""Algorithm 1 in whitened coordinates, for inverse memories R = (A + gamma I)^-1 stored in float64.
Rounding of R is even over its entries, but C = R1^-1 - R0^-1 multiplies it by the large eigenvalues of A, so the small
eigenvalues of C drown and its rank is read too low. R0 - R1 has the same information before that amplification:
S = R0 C R0 = R0 R1^-1 (R0 - R1) has span {R0 phi(x_i)}. So rank, span test, PALS, scale and deflation all use S with
R0 phi(x) in place of phi(x). SLA (random start, interior point LPs) still works on the basis R0^-1 U of span(C)."""
import os, time, tempfile
import multiprocessing as mp
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from ipm import sla_ipm
W = {}


def pals_w(P, U, L, G, R0, iters=20):
    """PALS: for pattern P the x whose R0 phi(x) is closest to span(U); pattern again; repeat."""
    for _ in range(iters):
        B = R0[:, P] @ G[:, P].T; K = U.T @ B; N = B.T @ B; N = (N + N.T) / 2 + 1e-15 * np.trace(N) * np.eye(len(N))
        T = B - U @ K; _, X = eigh(T.T @ T, N, check_finite=False); x = X[:, 0]; u = x @ G
        if u[P].sum() < 0: x, u = -x, -u
        Pn = u > 0
        if (Pn == P).all(): break
        P = Pn
    f = R0 @ np.maximum(u, 0); a = U.T @ f; s = 1 / np.sqrt(np.sum(a ** 2 / L)); res = np.linalg.norm(f - U @ a) / np.linalg.norm(f)
    return s * x, s * a, float(res), P


def _init(d, G, R0, F):
    W.update(d=d, G=G, R0=R0, F=F, ver=-1)
    try: from threadpoolctl import threadpool_limits; W["lim"] = threadpool_limits(1)
    except ImportError: pass


def _trial(job):
    ver, seed = job; t = time.time(); G, R0 = W["G"], W["R0"]
    if ver != W["ver"]:
        z = np.load(f"{W['d']}/{ver}.npz"); W.update(U=z["U"], L=z["L"], V=np.linalg.qr(cho_solve(W["F"], z["U"]))[0], ver=ver)
    r = np.random.default_rng(seed); V = W["V"]
    if V.shape[1] == 1: P = V[:, 0] * np.sign(V[:, 0].sum()) > 1e-6 * np.abs(V).max()
    else:
        x, *_ = sla_ipm(r.random(len(V)) < .5, V, G, None, slack=10.0 ** -r.integers(4, 9))
        if x is None: return None, 1.0, time.time() - t
        P = x @ G > 0
    if P.sum() < G.shape[0]: return None, 1.0, time.time() - t
    _, _, res, P = pals_w(P, W["U"], W["L"], G, R0); return P, res, time.time() - t


def peel(R0, R1, G, workers=8, max_fail=60, budget=3600, seed=1, log=None, tolcap=0.01, known_n=None):
    D_ = (R0 - R1 + (R0 - R1).T) / 2; S = R0 @ cho_solve(cho_factor(R1), D_); S = (S + S.T) / 2
    l, U = np.linalg.eigh(S); k = l > 3 * max(-l[0], 1e-15 * l[-1]) if not known_n else np.arange(len(l)) >= len(l) - known_n; U, L = U[:, k], l[k]; m = len(L)
    levels = [t for t in (1e-5, 1e-4, 1e-3, 1e-2) if t <= tolcap]; tol = levels.pop(0)      # best fits first; loosened only when stuck
    st = dict(rank=m, tol=tol, found_per_tol={}, trials=0, stale=0, failed=0, workers=workers); found, fails, ver, job, t0 = [], 0, 0, 0, time.time()
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        np.savez(f"{d}/0.npz", U=U, L=L)
        with mp.get_context("fork").Pool(workers, _init, (d, G, R0, cho_factor(R0))) as pool:
            run = []
            while len(L) and (fails < max_fail or levels) and time.time() - t0 < budget:
                if fails >= max_fail: tol = levels.pop(0); fails = 0; st["tol"] = tol
                while len(run) < workers: run.append((ver, pool.apply_async(_trial, ((ver, [seed, job]),)))); job += 1
                new = False
                for q in [q for q in run if q[1].ready()]:
                    run.remove(q); P, res0, dt = q[1].get(); st["trials"] += 1; new = True
                    if P is None or not res0 < tol: st["failed"] += 1; fails += 1; continue
                    if not len(L): break
                    x, a, res, _ = pals_w(P, U, L, G, R0)
                    if not res < tol: st["stale"] += 1; continue
                    l2, Q = np.linalg.eigh(np.diag(L) - np.outer(a, a)); j = np.arange(len(l2)) != np.argmin(np.abs(l2))
                    if l2[0] < -max(1e-8, tol) * L.max(): st["failed"] += 1; fails += 1; continue
                    U, L = U @ Q[:, j], l2[j]; found.append(x); fails = 0; st["found_per_tol"][f"{tol:g}"] = st["found_per_tol"].get(f"{tol:g}", 0) + 1; ver += 1; np.savez(f"{d}/{ver}.npz", U=U, L=L)
                    old = min([q[0] for q in run] + [ver]) - 1
                    while old >= 0 and os.path.exists(f"{d}/{old}.npz"): os.remove(f"{d}/{old}.npz"); old -= 1
                    if log and ver % log == 0: print(f"  {ver}/{m} {time.time() - t0:.0f}s trials {st['trials']}", flush=True)
                if not new: time.sleep(.01)
            pool.terminate()
    H = R0 @ np.maximum(G.T @ np.array(found).T, 0) if found else np.zeros((len(l), 1))
    st.update(left=len(L), seconds=round(time.time() - t0, 1), sum_residual=float(np.linalg.norm(S - H @ H.T) / np.linalg.norm(l)),
              noise_level=float(np.linalg.norm(l[~k]) / np.linalg.norm(l)), stop="rank exhausted" if not len(L) else ("failure streak" if fails >= max_fail else "time limit"))
    return np.array(found), st
