"""Algorithm 1 with parallel trials. Every worker runs the trial of attack.peel_lcp (vertex LP, then SLA) on the latest
span; the master verifies each candidate against the CURRENT span, exactly as in step d), and deflates one at a time.
A candidate that was already removed no longer lies in the span, so it is counted as stale and not as a failure."""
import os, time, tempfile
import multiprocessing as mp
import numpy as np
from attack import lp_vertex, refine, sla, pals, pals_hom, subspace, subspace_weyl
from ipm import sla_ipm

W = {}


def _init(path, G, c, tol, f_tol, starts, use_sla):
    W.update(path=path, G=G, c=c, tol=tol, f_tol=f_tol, starts=starts, sla=use_sla, ver=-1)


def _load(ver):
    if ver != W["ver"]:
        z = np.load(f"{W['path']}/{ver}.npz"); W.update(V=z["V"], L=z["L"], ver=ver)
    return W["V"], W["L"]


def _polish(P, V, L, G, c):
    return pals_hom(P, V, G, L, iters=5) if c is None else pals(P, V, G, c, iters=5)


def _trial(job):
    P, how, ver, dt = _find(job)
    if P is None: return None, None, how, dt
    x, phi, res, _ = _polish(P, W["V"], W["L"], W["G"], W["c"])
    return phi > 0, float(res), how, dt


def _find(job):
    ver, seed = job
    V, L = _load(ver); G, c, tol = W["G"], W["c"], W["tol"]; rng = np.random.default_rng(seed); t0 = time.time()
    m = V.shape[1]
    if m == 1:
        w = V[:, 0] * np.sign(V[:, 0].sum()); return w > 1e-9 * w.max(), "lp", ver, time.time() - t0
    fast = W["sla"] == "ipm"                          # SLA from a random pattern, interior point LPs, no vertex LP
    a0 = None if fast else lp_vertex(V, rng) if W["starts"] is None or not W["sla"] else None
    if a0 is not None:
        a, nz, neg = refine(V, a0)
        if a is not None and nz >= m - 1 + max(10, m // 10) and neg < 1e-8:
            w = V @ a; w = w * np.sign(w.sum()); return w > max(1e-9, W["f_tol"]) * w.max(), "lp", ver, time.time() - t0
    if not W["sla"]:
        if a0 is None: return None, "lp", ver, time.time() - t0
        w = V @ a0; return w > 1e-3 * w.max(), "lp", ver, time.time() - t0
    if W["starts"] is not None: P0 = W["starts"][rng.integers(len(W["starts"]))]
    else: P0 = (V @ a0) > 0 if a0 is not None else rng.random(len(V)) < 0.5
    tau = 0.0
    if tol > 1e-8: tau = 3 * tol * (np.sqrt(2.0) / len(V) if c is None else np.sqrt(L.sum() / m / len(V)))
    x, w, f, _ = sla_ipm(~P0, V, G, c, slack=tau) if fast else sla(~P0, V, G, c, slack=tau)
    if x is None or f > max(W["f_tol"], 1e-5 if fast else 0): return None, "sla", ver, time.time() - t0
    return (x @ G + (0.0 if c is None else c)) > 0, "sla", ver, time.time() - t0


def peel(C, G, c, tolcap=0.02, known_n=None, rank="weyl", workers=8, max_fail=300, budget=3600, starts=None,
         use_sla=True, tol_floor=1e-8, seed=1, log=None):
    V, L = subspace_weyl(C) if rank == "weyl" else subspace(C)
    lam = np.linalg.eigvalsh((C + C.T) / 2); theta = max(-lam[0], 1e-13 * lam[-1])
    if known_n:
        l, U = np.linalg.eigh((C + C.T) / 2); V, L = U[:, -known_n:], l[-known_n:]
    tol = float(min(tolcap, max(tol_floor, 10 * theta / L.min()))) if not known_n else tolcap
    st = dict(rank=V.shape[1], tol=tol, trials=0, stale=0, none=0, rej_span=0, rej_cert=0, via_lp=0, via_sla=0, workers=workers)
    found, fails, ver, t0, n_job, T = [], 0, 0, time.time(), 0, []
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        np.savez(f"{d}/0.npz", V=V, L=L)
        with mp.get_context("fork").Pool(workers, _init, (d, G, c, tol, max(1e-6, tol), starts, use_sla)) as pool:
            run = []
            while V.shape[1] and fails < max_fail and time.time() - t0 < budget:
                while len(run) < workers:
                    run.append(pool.apply_async(_trial, ((ver, [seed, n_job]),))); n_job += 1
                done = [r for r in run if r.ready()]
                if not done: time.sleep(0.01); continue
                run = [r for r in run if not r.ready() and r not in done]
                for r in done:
                    P, res0, how, dt = r.get(); st["trials"] += 1; T.append(dt)
                    if not V.shape[1]: break
                    if P is None: st["none"] += 1; fails += 1; continue
                    if not res0 < tol: st["rej_span"] += 1; fails += 1; continue
                    x, phi, res, _ = _polish(P, V, L, G, c)
                    if not res < tol: st["stale"] += 1; continue          # valid when found, removed meanwhile
                    b = V.T @ phi; l2, U2 = np.linalg.eigh(np.diag(L) - np.outer(b, b))
                    if l2.min() < -max(1e-8, tol) * L.max(): st["rej_cert"] += 1; fails += 1; continue
                    k = np.arange(len(l2)) != np.argmin(np.abs(l2)); V, L = V @ U2[:, k], l2[k]
                    found.append(x); st["via_" + how] += 1; fails = 0; ver += 1
                    np.savez(f"{d}/{ver}.npz", V=V, L=L)
                    if log and ver % log == 0: print(f"  {ver}/{st['rank']} {time.time() - t0:.0f}s trials {st['trials']} fails-in-row {fails}", flush=True)
            pool.terminate()
    # check without ground truth: the accepted samples must add up to C, up to the part of C that is not signal
    l, U = np.linalg.eigh((C + C.T) / 2); keep = len(l) - st["rank"]; nC = np.linalg.norm(l)
    noise = float(np.sqrt((l[:keep] ** 2).sum()) / nC)
    H = np.maximum(np.array(found) @ G + (0.0 if c is None else c), 0.0) if found else np.zeros((1, len(C)))
    resid = float(np.linalg.norm(C - H.T @ H) / nC); st.update(sum_residual=resid, noise_level=noise)
    st.update(left=int(V.shape[1]), seconds=round(time.time() - t0, 1), trial_seconds=float(np.median(T)) if T else None, fails_at_end=fails,
              stop="rank exhausted" if not V.shape[1] else ("failure streak" if fails >= max_fail else "time limit"))
    return np.array(found), st
