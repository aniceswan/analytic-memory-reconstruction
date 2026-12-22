"""E9 — ACIL γ = 0.1, penyerang yang TAHU n = 200 (subruang top-n, bukan rank Weyl). 2 pekerjaan paralel.
OMP 4 thread di setiap proses, sama dengan kernel acil_max, supaya pembulatan invers R (dan ΔA) identik dengan run Weyl.
Embedding/fase/W_fe dari output kernel e9-acilmax-1kelas-g01 (base_*.npz); kode & data dari dataset e9-memory-leak-code."""
import os, sys, glob, shutil, subprocess, time
JOBS = [["0.02", "known_n"], ["0.05", "known_n"]]
BUDGET, MAXF = "39600", "300"
SCRIPT = '"""ACIL dengan γ kecil: penyerang yang TAHU n (ukuran fase) mengupas di subruang top-n dari ΔA hasil hitung,\nbukan di subruang rank Weyl. Embedding (60.000 × 64), indeks fase, dan W_fe diambil dari base_acilmax_*.npz\nrun Kaggle, jadi datanya identik; ΔA = R_k⁻¹ − R_{k−1}⁻¹ dihitung ulang di sini persis seperti run.py acil_max\n(pembulatannya bisa sedikit berbeda dari Kaggle karena BLAS/jumlah thread berbeda).\n\nPemakaian: python3 -I acil_known_n.py <base_npz> <gamma> <tol> <budget_s> [max_fail=300] [known_n|weyl]\n  known_n: r = n eigenpair teratas;  weyl: r = jumlah eigenvalue > 3·|λ_min| (kontrol, sama dengan acil_max).\nHasil: $E9_RES_DIR/results_acil_knownn_<tag>.json dan cands_acil_knownn_<tag>.npz."""\nimport sys, os, json\nimport numpy as np\nE9 = os.path.dirname(os.path.abspath(__file__))\nsys.path.insert(0, E9)\nfrom run import data, gram, match, _account          # noqa: E402\nfrom attack import peel_lcp                           # noqa: E402\nfrom scipy.linalg import cho_factor, cho_solve        # noqa: E402\n\nbp, gamma, tol, budget = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])\nmaxf = int(sys.argv[5]) if len(sys.argv) > 5 else 300\nmode = sys.argv[6] if len(sys.argv) > 6 else "known_n"\nassert mode in ("known_n", "weyl"), mode\nRES = os.environ.get("E9_RES_DIR", os.getcwd())\n\nb = np.load(bp, allow_pickle=False)\nFemb = np.asarray(b["Femb"], dtype=np.float64)\nph = np.asarray(b["ph"], dtype=np.int64)\nWfe = np.asarray(b["Wfe"], dtype=np.float64)\nsrc = json.loads(str(b["meta"]))\nX, y, *_ = data()\nbase = np.where(y < 5)[0]\nn, D = len(ph), Wfe.shape[1]\nA0 = gram(Femb[base], Wfe, None)\ndA = gram(Femb[ph], Wfe, None)\nI = np.eye(D)\nR0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2\nR1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2\ndA_hat = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2\nlam, U = np.linalg.eigh(dA_hat)\nfloor = max(-lam.min(), 1e-13 * lam.max())\nrank_weyl = int((lam > 3 * floor).sum())\nr = n if mode == "known_n" else rank_weyl\ntop = np.argsort(lam)[::-1][:r]\nV, L = U[:, top], lam[top]\ntag = f"{src[\'config\']}_g{gamma:g}_tol{tol:g}_{mode}"\nmeta = dict(config=src["config"], gamma=gamma, n=n, mode=mode, tol=tol, max_fail=maxf, budget=budget,\n            rank_used=r, rank_weyl=rank_weyl, floor_rel=float(floor / lam.max()),\n            dA_rel_error=float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA)),\n            kaggle_dA_rel_error=src.get("dA_rel_error"), threads=os.environ.get("OMP_NUM_THREADS"))\nprint("mulai", json.dumps(meta), flush=True)\n\nrng = np.random.default_rng(1)\nst0 = dict(rank=r, lp_calls=0, via_lp=0, via_sla=0, rejected=0, rej_sla=0, rej_span=0, rej_cert=0, sla_calls=0, sla_iters=[])\nstate = dict(V=V, L=L, found=[], st=st0, fails=0, rng=rng.bit_generator.state, elapsed=0.0)\nfound, st = peel_lcp(dA_hat, Wfe, None, rng=rng, time_budget=budget, max_fail=maxf, f_tol=max(1e-6, tol),\n                     span_tol=tol, cert_tol=max(1e-8, tol), verbose=True, state=state)\nstop = ("selesai (rank habis)" if st["remaining_rank"] == 0 else\n        "gagal beruntun" if st.get("fails_at_end", 0) >= maxf else "batas waktu")\nrow = dict(meta, verified=len(found), time=st["time"], stop=stop, remaining_rank=st["remaining_rank"],\n           rej_sla=st["rej_sla"], rej_span=st["rej_span"], rej_cert=st["rej_cert"], via_lp=st["via_lp"],\n           via_sla=st["via_sla"])\nif found:\n    Fh = np.array(found)\n    Fs = Femb[ph]\n    dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T\n    nn1 = dd.argmin(1)\n    kind = _account(nn1, set(ph.tolist()))\n    err, idx = match(Fs, found)\n    row.update(cand_benar=kind.count("benar"), cand_duplikat=kind.count("duplikat"), cand_salah=kind.count("salah"),\n               precision=kind.count("benar") / len(kind), lt_1pct=int(len(set(idx[err < 1e-2].tolist()))),\n               lt_10pct=int(len(set(idx[err < 1e-1].tolist()))), median_err=float(np.median(err)))\n    np.savez_compressed(os.path.join(RES, f"cands_acil_knownn_{tag}.npz"), found=Fh, nn1=nn1, kind=np.array(kind),\n                        err_to_nearest_private=err, nearest_private=ph[idx], phase=ph)\nelse:\n    row.update(cand_benar=0, cand_duplikat=0, cand_salah=0, precision=None, lt_1pct=0, lt_10pct=0, median_err=None)\nprint("acil_known_n", json.dumps(row), flush=True)\njson.dump(row, open(os.path.join(RES, f"results_acil_knownn_{tag}.json"), "w"), indent=1)\n'
src = os.path.dirname(glob.glob("/kaggle/input/**/attack.py", recursive=True)[0])
base = glob.glob("/kaggle/input/**/base_acilmax_1kelas_n200_g0.1.npz", recursive=True)[0]
W = "/tmp/eks"
os.makedirs(f"{W}/e9_memory_leak", exist_ok=True); os.makedirs(f"{W}/data/FashionMNIST/raw", exist_ok=True)
for f in ("attack.py", "run.py"):
    shutil.copy(os.path.join(src, f), f"{W}/e9_memory_leak/")
for f in glob.glob(os.path.join(src, "*-ubyte")):
    shutil.copy(f, f"{W}/data/FashionMNIST/raw/")
open(f"{W}/e9_memory_leak/acil_known_n.py", "w").write(SCRIPT)
env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", E9_RES_DIR="/kaggle/working")
print("cpu:", os.cpu_count(), "base:", base, "jobs:", JOBS, flush=True)
procs = []
for tol, mode in JOBS:
    log = open(f"/kaggle/working/log_acil_knownn_tol{tol}_{mode}.txt", "w")
    procs.append(subprocess.Popen([sys.executable, "acil_known_n.py", base, "0.1", tol, BUDGET, MAXF, mode],
                                  cwd=f"{W}/e9_memory_leak", stdout=log, stderr=subprocess.STDOUT, env=env))
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    if time.time() - t0 > 11.4 * 3600:                     # pengaman batas sesi Kaggle 12 jam
        print("watchdog: menghentikan proses yang masih jalan", flush=True)
        for p in procs:
            if p.poll() is None:
                p.terminate()
        break
    print(f"{(time.time() - t0) / 60:.0f} mnt, status: {[p.poll() for p in procs]}", flush=True)
print("selesai, kode keluar:", [p.poll() for p in procs], flush=True)
