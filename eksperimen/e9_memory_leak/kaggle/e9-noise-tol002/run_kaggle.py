"""Jalankan beberapa eksperimen E9 paralel di Kaggle (CPU), tanpa batas waktu ketat.
Kode & data (Fashion-MNIST mentah) diambil dari dataset privat e9-memory-leak-code; hasil disalin ke /kaggle/working."""
import os, sys, glob, shutil, subprocess, time
JOBS = [['noise_long', '3e-06', '18000', '150', '0.02'], ['noise_long', '1e-05', '18000', '150', '0.02'], ['noise_long', '3e-05', '18000', '150', '0.02'], ['noise_long', '0.0001', '18000', '150', '0.02'], ['noise_long', '0.0003', '18000', '150', '0.02'], ['noise_long', '0.001', '18000', '150', '0.02']]
src = os.path.dirname(glob.glob("/kaggle/input/**/attack.py", recursive=True)[0])
W = "/tmp/eks"
os.makedirs(f"{W}/e9_memory_leak", exist_ok=True); os.makedirs(f"{W}/data/FashionMNIST/raw", exist_ok=True)
for f in ("attack.py", "run.py"):
    shutil.copy(os.path.join(src, f), f"{W}/e9_memory_leak/")
assert "tolcap = float(sys.argv[5])" in open(f"{W}/e9_memory_leak/run.py").read(), "dataset masih versi lama (tanpa tolcap)"
for f in glob.glob(os.path.join(src, "*-ubyte")):
    shutil.copy(f, f"{W}/data/FashionMNIST/raw/")
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
print("cpu:", os.cpu_count(), "jobs:", JOBS, flush=True)
procs = []
for args in JOBS:
    log = open(f"/kaggle/working/log_{'_'.join(args)}.txt", "w")
    procs.append(subprocess.Popen([sys.executable, "run.py"] + args, cwd=f"{W}/e9_memory_leak", stdout=log,
                                  stderr=subprocess.STDOUT, env=env))
t0 = time.time()

def collect():
    for f in glob.glob(f"{W}/e9_memory_leak/results_*_long*.json") + glob.glob(f"{W}/e9_memory_leak/*.npz"):
        shutil.copy(f, "/kaggle/working/")

while any(p.poll() is None for p in procs):
    time.sleep(300); collect()
    if time.time() - t0 > 11.4 * 3600:                     # pengaman batas sesi Kaggle 12 jam
        print("watchdog: menghentikan proses yang masih jalan", flush=True)
        for p in procs:
            if p.poll() is None:
                p.terminate()
        break
    print(f"{(time.time() - t0) / 60:.0f} mnt, status: {[p.poll() for p in procs]}", flush=True)
collect()
print("selesai, kode keluar:", [p.poll() for p in procs], flush=True)
