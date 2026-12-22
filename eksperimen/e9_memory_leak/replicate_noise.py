"""Which noise level stops the attacker who knows n? Fresh client (n = 50), feature map and noise per seed, d = 196, D = 512.
python3 replicate_noise.py <sigma> <tolcap> <seed> <workers> <budget_s>"""
import sys, os, json
import numpy as np
from run import data
from attack import features, match
from parallel_peel import peel
sg, cap, seed, workers, budget = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
HERE = os.path.dirname(os.path.abspath(__file__)); X = data(pool=True)[0]; r = np.random.default_rng(seed); n = 50
G, c = r.standard_normal((196, 512)) / 14, r.standard_normal(512) * .5; ph = r.choice(len(X), n, replace=False); F = features(X[ph], G, c)
N = r.standard_normal((512, 512)); s = np.median((F ** 2).sum(1)); C = F.T @ F + sg * s * (N + N.T) / np.sqrt(2)
found, st = peel(C, G, c, tolcap=cap, known_n=n, workers=workers, max_fail=150, budget=budget, seed=seed, use_sla="ipm")
row = dict(sigma=sg, tolcap=cap, seed=seed, n=n, known_n=True, correct=0, wrong=0, **st)
if len(found):
    nn = ((found ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * found @ X.T).argmin(1); ok = len(set(nn[np.isin(nn, ph)].tolist()))
    e, _ = match(X[ph], found); row.update(correct=ok, wrong=len(found) - ok, median_err=float(np.median(e)), within_10pct=int((e < .1).sum()))
os.makedirs(f"{HERE}/replication", exist_ok=True); json.dump(row, open(f"{HERE}/replication/noise_s{sg:g}_t{cap:g}_seed{seed}.json", "w"), indent=1); print(json.dumps(row), flush=True)
