"""Pengupasan dua tahap E9 (acil_repeel) di Kaggle CPU. Kandidat tahap 1 diambil dari output kernel acil_max
yang dilampirkan lewat kernel_sources (/kaggle/input/<kernel>/)."""
import os, sys, glob, shutil, subprocess, time
ARGS = ['acil_repeel', '/kaggle/input', '1kelas_n200_g0.1', '0.003', '0.05', '300', '38700', '4']
src = os.path.dirname(glob.glob("/kaggle/input/**/attack.py", recursive=True)[0])
W = "/tmp/eks"
os.makedirs(f"{W}/e9_memory_leak", exist_ok=True); os.makedirs(f"{W}/data/FashionMNIST/raw", exist_ok=True)
for f in ("attack.py", "run.py"):
    shutil.copy(os.path.join(src, f), f"{W}/e9_memory_leak/")
assert "def exp_acil_repeel" in open(f"{W}/e9_memory_leak/run.py").read(), "versi kode di dataset terlalu lama"
for f in glob.glob(os.path.join(src, "*-ubyte")):
    shutil.copy(f, f"{W}/data/FashionMNIST/raw/")
print("kandidat tahap 1 tersedia:", sorted(glob.glob("/kaggle/input/**/cands_acilmax_*.npz", recursive=True)), flush=True)
env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", E9_CKPT_DIR="/kaggle/working")
log = open(f"/kaggle/working/log_{'_'.join(ARGS[2:])}.txt", "w")
p = subprocess.Popen([sys.executable, "run.py"] + list(ARGS), cwd=f"{W}/e9_memory_leak", stdout=log, stderr=subprocess.STDOUT, env=env)
t0 = time.time()
while p.poll() is None:
    time.sleep(120)
    if time.time() - t0 > 11.5 * 3600:
        print("watchdog: hentikan proses", flush=True); p.terminate(); break
print("selesai, kode keluar:", p.poll(), "menit:", round((time.time() - t0) / 60), flush=True)
