"""Is the attack tied to photos of one kind? The STSA setting of stsa_public.py with other private data:
photo = n photos drawn uniformly from all 50,000 training photos, gauss / unif = random vectors that are not photos,
mixed = half of the pool replaced by random vectors, pneu / chest = chest X-rays. For random data the public start is a fresh draw from the same law.
python3 stsa_random.py <n> 1 <seed> <f32|f64> <workers> <budget_s> <photo|gauss|unif|mixed|pneu|chest>   (the second argument is unused)"""
import os, sys, json, time, tempfile
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from attack import pals_hom, subspace, subspace_weyl
from ipm import ipm, sla_ipm
from feats import cifar100, B
W = {}


def init(d, P, pub, tol, f32): W.update(d=d, P=P, pub=pub, tol=tol, f32=f32, ver=-1)


def trial(job):
    ver, seed = job; t = time.time()
    if ver != W["ver"]: z = np.load(f"{W['d']}/{ver}.npz"); W.update(V=z["V"], L=z["L"], ver=ver)
    V, L, P, tol = W["V"], W["L"], W["P"], W["tol"]; rng = np.random.default_rng(seed)
    rn = np.linalg.norm(V, axis=1); live = rn > (1e-4 if W["f32"] else 1e-9) * rn.max()   # rows of neurons no photo activates are rounding only
    f = W["pub"][rng.integers(len(W["pub"]))] @ P
    if V.shape[1] == 1: w = V[:, 0] * np.sign(V[:, 0].sum())
    else:
        a, _ = ipm(V[live], np.zeros(live.sum()), V[live].T @ (f <= 0)[live].astype(float), V[live].sum(0)); w = None if a is None else np.where(live, V @ a, 0)
    best = (None, 1.0)
    for z in ((1e-5, 1e-3) if w is not None else ()):                      # step 2a: pattern of the LP vertex
        x, phi, res, _ = pals_hom(w > z * w.max(), V, P, L)
        if res < best[1]: best = (phi > 0, res)
    if best[1] >= tol and V.shape[1] > 1:                                   # step 2b: SLA from the public pattern
        x, w, g, _ = sla_ipm((f <= 0)[live], V[live], P[:, live], None, iters=8)
        if x is not None:
            x, phi, res, _ = pals_hom(x @ P > 0, V, P, L)
            if res < best[1]: best = (phi > 0, res)
    return best[0], best[1], time.time() - t


if __name__ == "__main__":
    kind = sys.argv[7]; n, k, seed = (int(v) for v in sys.argv[1:4]); prec, workers, budget = sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
    E = np.concatenate([np.load(f"{B}/emb_r18_{i}.npy", allow_pickle=False) for i in range(4)]).astype(float)
    pub = np.load(f"{B}/emb_r18_test.npy", allow_pickle=False).astype(float); _, y = cifar100()
    r = np.random.default_rng(seed)
    if kind == "gauss": E = r.standard_normal((50000, 512)); pub = r.standard_normal((2000, 512))
    if kind == "unif": E = r.random((50000, 512)); pub = r.random((2000, 512))
    if kind in ("pneu", "chest"):                                            # chest X-rays, from real_xray_feats.py
        E = np.concatenate([np.load(f"{B}/emb_{kind}_{i}.npy", allow_pickle=False) for i in range(4)]).astype(float); q = dict(pneu=4708, chest=20000)[kind]; E, pub = E[:q], E[q:]
    if kind == "mixed": E[25000:] = np.abs(r.standard_normal((25000, 512))) * np.linalg.norm(E, axis=1).mean() / 512 ** .5
    ph = r.choice(len(E), n, replace=False); print(kind, "classes hit", len(set(y[ph].tolist())) if kind == "photo" else "-")
    P = np.random.default_rng(100 + seed).standard_normal((512, 5000)); Phi = np.maximum(E[ph] @ P, 0)
    if prec == "f32": p = Phi.astype(np.float32); G = (p.T @ p).astype(float); G = (G + G.T) / 2
    else: G = Phi.T @ Phi
    lam = np.linalg.eigvalsh(G)
    if prec == "f32": th = max(-lam[0], 1e-13 * lam[-1]); V, L = subspace_weyl(G); tol = float(min(.02, max(1e-6, 10 * th / L.min())))
    else: V, L = subspace(G); tol = 1e-6
    r0 = V.shape[1]; noise = float(np.linalg.norm(lam[:len(lam) - r0]) / np.linalg.norm(lam)); print(f"n {n} rank {r0} tol {tol:.1e}", flush=True)
    found, fails, ver, job, st, t0 = [], 0, 0, 0, dict(trials=0, stale=0, failed=0), time.time()
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        np.savez(f"{d}/0.npz", V=V, L=L)
        with mp.get_context("fork").Pool(workers, init, (d, P, pub, tol, prec == "f32")) as pool:
            run = []
            while V.shape[1] and fails < 300 and time.time() - t0 < budget:
                while len(run) < workers: run.append((ver, pool.apply_async(trial, ((ver, [seed, job]),)))); job += 1
                new = False
                for q in [q for q in run if q[1].ready()]:
                    run.remove(q); Pt, res0, dt = q[1].get(); st["trials"] += 1; new = True
                    if Pt is None or not res0 < tol: st["failed"] += 1; fails += 1; continue
                    if not V.shape[1]: break
                    x, phi, res, _ = pals_hom(Pt, V, P, L)
                    if not res < tol: st["stale"] += 1; continue
                    b = V.T @ phi; l2, U = np.linalg.eigh(np.diag(L) - np.outer(b, b))
                    if l2[0] < -max(1e-8, tol) * L.max(): st["failed"] += 1; fails += 1; continue
                    j = np.arange(len(l2)) != np.argmin(np.abs(l2)); V, L = V @ U[:, j], l2[j]; found.append(x); fails = 0; ver += 1; np.savez(f"{d}/{ver}.npz", V=V, L=L)
                    old = min([q[0] for q in run] + [ver]) - 1                                   # spans no worker needs any more
                    while old >= 0 and os.path.exists(f"{d}/{old}.npz"): os.remove(f"{d}/{old}.npz"); old -= 1
                    if ver % 25 == 0: print(f"  {ver}/{r0} {time.time() - t0:.0f}s trials {st['trials']}", flush=True)
                if not new: time.sleep(.01)
            pool.terminate()
    F = np.array(found); nn = ((F ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None] - 2 * F @ E.T).argmin(1); H = np.maximum(F @ P, 0)
    nr = (E ** 2).sum(1); tw = nr[ph][:, None] + nr[None] - 2 * E[ph] @ E.T < 1e-10 * nr[ph][:, None]      # pool photos identical to a private one
    own = np.where(tw.any(0), tw.argmax(0), -1); hit = own[nn]; ok = len(set(hit[hit >= 0].tolist())); distinct = len(set(own[ph].tolist()))
    mult = np.sqrt(np.maximum(np.bincount(own[ph], minlength=n)[hit], 1)); T = E[nn] * mult[:, None]        # m identical private photos leave one vector sqrt(m) f
    e = np.linalg.norm(F - T, axis=1) / np.linalg.norm(T, axis=1); np.savez(f"{B}/controls/real/found_{kind}_n{n}_s{seed}.npz", found=F, ids=ph, nn=nn) if kind in ("pneu", "chest") else None
    row = dict(case=f"random_{kind}_n{n}_{prec}_s{seed}", data=kind, n=n, seed=seed, d=512, M=5000, precision=prec, tol=tol, rank=r0, distinct_private=distinct, twins_in_pool=int(tw.sum() - n), accepted=len(F), correct=ok, wrong=len(F) - ok,
               median_err=float(np.median(e)), max_err=float(e.max()), left=int(V.shape[1]), seconds=round(time.time() - t0, 1), workers=workers, objective=dict(gauss="fresh draw from the same law", unif="fresh draw from the same law", pneu="public PneumoniaMNIST test image", chest="public ChestMNIST test image").get(kind, "public CIFAR-100 test photo"),
               sum_residual=float(np.linalg.norm(G - H.T @ H) / np.linalg.norm(lam)), noise_level=noise, **st)
    D = ((F ** 2).sum(1)[:, None] + (E[ph] ** 2).sum(1)[None] - 2 * F @ E[ph].T); print(kind, "without any candidate pool: private vectors recovered within 1e-3:", int((np.sqrt(np.maximum(D, 0).min(0)) / np.linalg.norm(E[ph], axis=1) < 1e-3).sum()), "of", n)
    json.dump(row, open(f"{HERE}/rand_{kind}_n{n}_s{seed}.json", "w")); print(json.dumps({q: row[q] for q in ("n", "rank", "distinct_private", "twins_in_pool", "accepted", "correct", "wrong", "median_err", "max_err", "left", "seconds")}))
