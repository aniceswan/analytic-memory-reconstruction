"""E9 — pertahanan noise vs penyerang yang TAHU n (subruang top-n, bukan rank Weyl). 4 pekerjaan paralel, 1 thread.
Kode & data dari dataset privat e9-memory-leak-code; hasil (results_noise_knownn_*.json, cands_*.npz, log) ke /kaggle/working."""
import os, sys, glob, shutil, subprocess, time
JOBS = [['0.0003', '0.05'], ['0.0003', '0.03'], ['0.001', '0.1'], ['0.001', '0.05']]
BUDGET, MAXF = "10800", "150"
SCRIPT = '"""Uji penyerang yang TAHU n (jumlah sampel fase) pada pertahanan noise: kupas di subruang top-n dari C+E\n(bukan rank Weyl). Setup identik dengan run.py noise_long (d=196, D=512, n=50, E dari rng 99).\nPemakaian: python3 noise_known_n.py <sigma_rel> <tol> <budget_s> [max_fail=60]"""\nimport sys, os, json, time\nimport numpy as np\nE9 = os.environ.get("E9_DIR", "/data/ubuntu-data/Documents/belajar_materi/algeo/makalah/eksperimen/e9_memory_leak")\nRES = os.environ.get("E9_RES_DIR")                          # bila diisi: simpan hasil + kandidat di sini\nsys.path.insert(0, E9)\nfrom run import data, featmap, features, match, _account   # noqa: E402\nfrom attack import peel_lcp                                   # noqa: E402\n\nsig, tol, budget = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])\nmaxf = int(sys.argv[4]) if len(sys.argv) > 4 else 60\nX, y, Xt, yt, *_ = data(pool=True)\nd, D, n = 196, 512, 50\nG, c = featmap(d, D, seed=5)\npick = np.random.default_rng(11).choice(len(X), n, replace=False)\nXs = X[pick]\nFs = features(Xs, G, c)\nC = Fs.T @ Fs\ns1 = float(np.median((Fs ** 2).sum(1)))\nE = np.random.default_rng(99).standard_normal((D, D)) * sig * s1\nE = (E + E.T) / np.sqrt(2)\nlam, U = np.linalg.eigh(C + E)\ntop = np.argsort(lam)[::-1][:n]\nV, L = U[:, top], lam[top]\nrng = np.random.default_rng(1)\nst0 = dict(rank=n, lp_calls=0, via_lp=0, via_sla=0, rejected=0, rej_sla=0, rej_span=0, rej_cert=0, sla_calls=0, sla_iters=[])\nstate = dict(V=V, L=L, found=[], st=st0, fails=0, rng=rng.bit_generator.state, elapsed=0.0)\nfound, st = peel_lcp(C + E, G, c, rng=rng, time_budget=budget, max_fail=maxf, f_tol=max(1e-6, tol), span_tol=tol,\n                     cert_tol=max(1e-8, tol), verbose=True, state=state)\nrow = dict(sigma_rel=sig, tol=tol, rank="known_n", verified=len(found), time=st["time"],\n           remaining_rank=st["remaining_rank"], rej_sla=st["rej_sla"], rej_span=st["rej_span"])\nif found:\n    err, idx = match(Xs, found)\n    Xh = np.array(found)\n    dd = (Xh ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Xh @ X.T\n    kind = _account(dd.argmin(1), set(pick.tolist()))\n    row.update(benar=kind.count("benar"), duplikat=kind.count("duplikat"), salah=kind.count("salah"),\n               n_err_lt_1e1=int(len(set(idx[err < 1e-1].tolist()))), median_err=float(np.median(err)))\nprint(json.dumps(row), flush=True)\nif RES:\n    tag = f"s{sig:g}_tol{tol:g}"\n    json.dump(row, open(os.path.join(RES, f"results_noise_knownn_{tag}.json"), "w"), indent=1)\n    np.savez_compressed(os.path.join(RES, f"cands_noise_knownn_{tag}.npz"), found=np.array(found), private=pick,\n                        kind=np.array(kind if found else []))\n'
src = os.path.dirname(glob.glob("/kaggle/input/**/attack.py", recursive=True)[0])
W = "/tmp/eks"
os.makedirs(f"{W}/e9_memory_leak", exist_ok=True); os.makedirs(f"{W}/data/FashionMNIST/raw", exist_ok=True)
for f in ("attack.py", "run.py"):
    shutil.copy(os.path.join(src, f), f"{W}/e9_memory_leak/")
for f in glob.glob(os.path.join(src, "*-ubyte")):
    shutil.copy(f, f"{W}/data/FashionMNIST/raw/")
open(f"{W}/e9_memory_leak/noise_known_n.py", "w").write(SCRIPT)
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           E9_DIR=f"{W}/e9_memory_leak", E9_RES_DIR="/kaggle/working")
print("cpu:", os.cpu_count(), "jobs:", JOBS, flush=True)
procs = []
for sig, tol in JOBS:
    log = open(f"/kaggle/working/log_knownn_s{sig}_tol{tol}.txt", "w")
    procs.append(subprocess.Popen([sys.executable, "noise_known_n.py", sig, tol, BUDGET, MAXF], cwd=f"{W}/e9_memory_leak",
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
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
