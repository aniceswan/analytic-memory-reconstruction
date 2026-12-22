"""ACIL dengan γ kecil: penyerang yang TAHU n (ukuran fase) mengupas di subruang top-n dari ΔA hasil hitung,
bukan di subruang rank Weyl. Embedding (60.000 × 64), indeks fase, dan W_fe diambil dari base_acilmax_*.npz
run Kaggle, jadi datanya identik; ΔA = R_k⁻¹ − R_{k−1}⁻¹ dihitung ulang di sini persis seperti run.py acil_max
(pembulatannya bisa sedikit berbeda dari Kaggle karena BLAS/jumlah thread berbeda).

Pemakaian: python3 -I acil_known_n.py <base_npz> <gamma> <tol> <budget_s> [max_fail=300] [known_n|weyl]
  known_n: r = n eigenpair teratas;  weyl: r = jumlah eigenvalue > 3·|λ_min| (kontrol, sama dengan acil_max).
Hasil: $E9_RES_DIR/results_acil_knownn_<tag>.json dan cands_acil_knownn_<tag>.npz."""
import sys, os, json
import numpy as np
E9 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, E9)
from run import data, gram, match, _account          # noqa: E402
from attack import peel_lcp                           # noqa: E402
from scipy.linalg import cho_factor, cho_solve        # noqa: E402

bp, gamma, tol, budget = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
maxf = int(sys.argv[5]) if len(sys.argv) > 5 else 300
mode = sys.argv[6] if len(sys.argv) > 6 else "known_n"
assert mode in ("known_n", "weyl"), mode
RES = os.environ.get("E9_RES_DIR", os.getcwd())

b = np.load(bp, allow_pickle=False)
Femb = np.asarray(b["Femb"], dtype=np.float64)
ph = np.asarray(b["ph"], dtype=np.int64)
Wfe = np.asarray(b["Wfe"], dtype=np.float64)
src = json.loads(str(b["meta"]))
X, y, *_ = data()
base = np.where(y < 5)[0]
n, D = len(ph), Wfe.shape[1]
A0 = gram(Femb[base], Wfe, None)
dA = gram(Femb[ph], Wfe, None)
I = np.eye(D)
R0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2
R1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2
dA_hat = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
lam, U = np.linalg.eigh(dA_hat)
floor = max(-lam.min(), 1e-13 * lam.max())
rank_weyl = int((lam > 3 * floor).sum())
r = n if mode == "known_n" else rank_weyl
top = np.argsort(lam)[::-1][:r]
V, L = U[:, top], lam[top]
tag = f"{src['config']}_g{gamma:g}_tol{tol:g}_{mode}"
meta = dict(config=src["config"], gamma=gamma, n=n, mode=mode, tol=tol, max_fail=maxf, budget=budget,
            rank_used=r, rank_weyl=rank_weyl, floor_rel=float(floor / lam.max()),
            dA_rel_error=float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA)),
            kaggle_dA_rel_error=src.get("dA_rel_error"), threads=os.environ.get("OMP_NUM_THREADS"))
print("mulai", json.dumps(meta), flush=True)

rng = np.random.default_rng(1)
st0 = dict(rank=r, lp_calls=0, via_lp=0, via_sla=0, rejected=0, rej_sla=0, rej_span=0, rej_cert=0, sla_calls=0, sla_iters=[])
state = dict(V=V, L=L, found=[], st=st0, fails=0, rng=rng.bit_generator.state, elapsed=0.0)
CK = os.path.join(RES, f"ckpt_acil_knownn_{tag}.npz")   # checkpoint npz (tanpa pickle): lanjut bila laptop mati


def save_ckpt(sd):
    js = json.dumps(dict(st=sd["st"], fails=sd["fails"], rng=sd["rng"], elapsed=sd["elapsed"]))
    tmp = CK + ".tmp.npz"
    np.savez(tmp, V=sd["V"], L=sd["L"], found=(np.array(sd["found"], dtype=np.float64) if sd["found"] else np.zeros((0, Femb.shape[1]))), js=np.array(js))
    os.replace(tmp, CK)


if os.path.exists(CK):
    z = np.load(CK, allow_pickle=False)
    j = json.loads(str(z["js"]))
    state = dict(V=z["V"], L=z["L"], found=[f for f in z["found"]], st=j["st"], fails=j["fails"], rng=j["rng"],
                 elapsed=j["elapsed"])
    print(f"lanjut dari checkpoint: {len(state['found'])} ditemukan, {j['elapsed']:.0f} s", flush=True)
found, st = peel_lcp(dA_hat, Wfe, None, rng=rng, time_budget=budget, max_fail=maxf, f_tol=max(1e-6, tol),
                     span_tol=tol, cert_tol=max(1e-8, tol), verbose=True, state=state, checkpoint=save_ckpt,
                     ckpt_every=600.0)
stop = ("selesai (rank habis)" if st["remaining_rank"] == 0 else
        "gagal beruntun" if st.get("fails_at_end", 0) >= maxf else "batas waktu")
row = dict(meta, verified=len(found), time=st["time"], stop=stop, remaining_rank=st["remaining_rank"],
           rej_sla=st["rej_sla"], rej_span=st["rej_span"], rej_cert=st["rej_cert"], via_lp=st["via_lp"],
           via_sla=st["via_sla"])
if found:
    Fh = np.array(found)
    Fs = Femb[ph]
    dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
    nn1 = dd.argmin(1)
    kind = _account(nn1, set(ph.tolist()))
    err, idx = match(Fs, found)
    row.update(cand_benar=kind.count("benar"), cand_duplikat=kind.count("duplikat"), cand_salah=kind.count("salah"),
               precision=kind.count("benar") / len(kind), lt_1pct=int(len(set(idx[err < 1e-2].tolist()))),
               lt_10pct=int(len(set(idx[err < 1e-1].tolist()))), median_err=float(np.median(err)))
    np.savez_compressed(os.path.join(RES, f"cands_acil_knownn_{tag}.npz"), found=Fh, nn1=nn1, kind=np.array(kind),
                        err_to_nearest_private=err, nearest_private=ph[idx], phase=ph)
else:
    row.update(cand_benar=0, cand_duplikat=0, cand_salah=0, precision=None, lt_1pct=0, lt_10pct=0, median_err=None)
print("acil_known_n", json.dumps(row), flush=True)
json.dump(row, open(os.path.join(RES, f"results_acil_knownn_{tag}.json"), "w"), indent=1)
