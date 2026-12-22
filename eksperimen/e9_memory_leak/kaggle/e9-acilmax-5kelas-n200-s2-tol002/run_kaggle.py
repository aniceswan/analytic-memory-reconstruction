"""Satu run 'hasil maksimal' E9 per sesi Kaggle (CPU). Checkpoint ke /kaggle/working tiap 15 menit;
bila RESUME=True, lanjutkan dari output sesi sebelumnya (kernel_sources)."""
import os, sys, glob, shutil, subprocess, time
ARGS, RESUME = ['acil_max', '5kelas_n200_s2', '10', '300', '38700', '0.02'], False
src = os.path.dirname(glob.glob("/kaggle/input/**/attack.py", recursive=True)[0])
W = "/tmp/eks"
os.makedirs(f"{W}/e9_memory_leak", exist_ok=True); os.makedirs(f"{W}/data/FashionMNIST/raw", exist_ok=True)
for f in ("attack.py", "run.py"):
    shutil.copy(os.path.join(src, f), f"{W}/e9_memory_leak/")
assert "kelas_n(\\d+)(?:_s(\\d+))?" in open(f"{W}/e9_memory_leak/run.py").read(), "versi kode di dataset terlalu lama"
for f in glob.glob(os.path.join(src, "*-ubyte")):
    shutil.copy(f, f"{W}/data/FashionMNIST/raw/")
args = list(ARGS)
if RESUME:
    ck = glob.glob("/kaggle/input/**/ckpt_acilmax_*.pkl", recursive=True)
    assert ck, "checkpoint sesi sebelumnya tidak ditemukan"
    args += [os.path.dirname(ck[0])]
env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", E9_CKPT_DIR="/kaggle/working")
print("cpu:", os.cpu_count(), "args:", args, flush=True)
log = open(f"/kaggle/working/log_{'_'.join(a for a in ARGS)}{'_resume' if RESUME else ''}.txt", "w")
p = subprocess.Popen([sys.executable, "run.py"] + args, cwd=f"{W}/e9_memory_leak", stdout=log, stderr=subprocess.STDOUT, env=env)
t0 = time.time()
while p.poll() is None:
    time.sleep(120)
    if time.time() - t0 > 11.5 * 3600:                     # pengaman batas sesi 12 jam (checkpoint tetap ada)
        print("watchdog: hentikan proses; lanjutkan dari checkpoint", flush=True); p.terminate(); break
print("selesai, kode keluar:", p.poll(), "menit:", round((time.time() - t0) / 60), flush=True)
