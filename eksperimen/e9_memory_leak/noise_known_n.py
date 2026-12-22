"""Uji penyerang yang TAHU n (jumlah sampel fase) pada pertahanan noise: kupas di subruang top-n dari C+E
(bukan rank Weyl). Setup identik dengan run.py noise_long (d=196, D=512, n=50, E dari rng 99).
Pemakaian: python3 noise_known_n.py <sigma_rel> <tol> <budget_s> [max_fail=60]"""
import sys, os, json, time
import numpy as np
E9 = os.environ.get("E9_DIR", os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("E9_RES_DIR")                          # bila diisi: simpan hasil + kandidat di sini
sys.path.insert(0, E9)
from run import data, featmap, features, match, _account   # noqa: E402
from attack import peel_lcp                                   # noqa: E402

sig, tol, budget = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
maxf = int(sys.argv[4]) if len(sys.argv) > 4 else 60
X, y, Xt, yt, *_ = data(pool=True)
d, D, n = 196, 512, 50
G, c = featmap(d, D, seed=5)
pick = np.random.default_rng(11).choice(len(X), n, replace=False)
Xs = X[pick]
Fs = features(Xs, G, c)
C = Fs.T @ Fs
s1 = float(np.median((Fs ** 2).sum(1)))
E = np.random.default_rng(99).standard_normal((D, D)) * sig * s1
E = (E + E.T) / np.sqrt(2)
lam, U = np.linalg.eigh(C + E)
top = np.argsort(lam)[::-1][:n]
V, L = U[:, top], lam[top]
rng = np.random.default_rng(1)
st0 = dict(rank=n, lp_calls=0, via_lp=0, via_sla=0, rejected=0, rej_sla=0, rej_span=0, rej_cert=0, sla_calls=0, sla_iters=[])
state = dict(V=V, L=L, found=[], st=st0, fails=0, rng=rng.bit_generator.state, elapsed=0.0)
found, st = peel_lcp(C + E, G, c, rng=rng, time_budget=budget, max_fail=maxf, f_tol=max(1e-6, tol), span_tol=tol,
                     cert_tol=max(1e-8, tol), verbose=True, state=state)
row = dict(sigma_rel=sig, tol=tol, rank="known_n", verified=len(found), time=st["time"],
           remaining_rank=st["remaining_rank"], rej_sla=st["rej_sla"], rej_span=st["rej_span"])
if found:
    err, idx = match(Xs, found)
    Xh = np.array(found)
    dd = (Xh ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Xh @ X.T
    kind = _account(dd.argmin(1), set(pick.tolist()))
    row.update(benar=kind.count("benar"), duplikat=kind.count("duplikat"), salah=kind.count("salah"),
               n_err_lt_1e1=int(len(set(idx[err < 1e-1].tolist()))), median_err=float(np.median(err)))
print(json.dumps(row), flush=True)
if RES:
    tag = f"s{sig:g}_tol{tol:g}"
    json.dump(row, open(os.path.join(RES, f"results_noise_knownn_{tag}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RES, f"cands_noise_knownn_{tag}.npz"), found=np.array(found), private=pick,
                        kind=np.array(kind if found else []))
