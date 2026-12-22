"""ACIL phase with everything redrawn: backbone training seed, buffer, private samples (nothing shared with run.py acil_max).
python3 replicate_acil.py fmnist|cifar <classes> <n> <gamma> <D> <seed> <workers> <budget_s> [tolcap=0.02] [plain]
fmnist: MLP 784-256-64 trained on classes 0-4 of Fashion-MNIST.   cifar: public CIFAR-10 ResNet-32 embeddings (64-d) of
CIFAR-100, phase 1 = classes 0-49, the setting of the ACIL paper (it uses ResNet-32, a ReLU buffer without offset, CIFAR-100)."""
import sys, os, json, time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from attack import features, match
from parallel_peel import peel
import whitened_peel
kind, k, n, gamma, D, seed, workers, budget = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), float(sys.argv[8])
cap = float(sys.argv[9]) if len(sys.argv) > 9 else 0.02; known = len(sys.argv) > 10
HERE = os.path.dirname(os.path.abspath(__file__)); r = np.random.default_rng(seed)
if kind == "fmnist":
    import torch, torch.nn as nn, torch.nn.functional as F
    from run import data
    X, y, *_ = data(); torch.manual_seed(seed); torch.set_num_threads(4); first = 5; ncls = 10
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()); head = nn.Linear(64, 5)
    opt = torch.optim.Adam([*net.parameters(), *head.parameters()], 1e-3); b0 = np.where(y < 5)[0]
    Xb, yb = torch.tensor(X[b0], dtype=torch.float32), torch.tensor(y[b0]).long()
    for _ in range(5):
        p = torch.randperm(len(Xb))
        for i in range(0, len(Xb), 256):
            loss = F.cross_entropy(head(net(Xb[p[i:i + 256]])), yb[p[i:i + 256]]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): E = net(torch.tensor(X, dtype=torch.float32)).double().numpy()
else:
    B = os.path.expanduser("~/.local/share/algeo-audit"); first, ncls = 50, 100
    E = np.load(f"{B}/emb_r32_0.npy", allow_pickle=False).astype(float)
    y = np.fromfile(f"{B}/cifar/cifar-100-binary/train.bin", np.uint8).reshape(-1, 3074)[:, 1].astype(int)
G = r.standard_normal((64, D)); cl = r.choice(np.arange(first, ncls), k, replace=False)
ph = np.concatenate([r.choice(np.where(y == q)[0], n // k, replace=False) for q in cl])
def gram(ix):
    A = np.zeros((D, D))
    for b in np.array_split(ix, max(1, len(ix) // 4000)): f = features(E[b], G, None); A += f.T @ f
    return A
A0, dA = gram(np.where(y < first)[0]), gram(ph); I = gamma * np.eye(D)
R0, R1 = np.linalg.inv(A0 + I), np.linalg.inv(A0 + dA + I); R0, R1 = (R0 + R0.T) / 2, (R1 + R1.T) / 2      # all the attacker sees
C = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); C = (C + C.T) / 2
err = float(np.linalg.norm(C - dA) / np.linalg.norm(dA)); print(f"{kind} classes {cl} n {n} gamma {gamma} D {D} error of C {err:.1e}", flush=True)
found, st = whitened_peel.peel(R0, R1, G, workers=workers, budget=budget, seed=seed, log=20) if not known else peel(C, G, None, tolcap=cap, workers=workers, budget=budget, seed=seed, log=20, use_sla="ipm")
row = dict(kind=kind, classes=k, n=n, gamma=gamma, D=D, seed=seed, tolcap=cap, plain=known, C_rel_error=err, **st)
tag = f"{kind}_{k}c_n{n}_g{gamma:g}_D{D}_s{seed}_t{cap:g}" + ("_plain" if known else "_white")
if len(found):
    nn = ((found ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None] - 2 * found @ E.T).argmin(1); ok = len(set(nn[np.isin(nn, ph)].tolist()))
    e, _ = match(E[ph], found); row.update(correct=ok, wrong=len(found) - ok, median_err=float(np.median(e)), max_err=float(e.max()))
    os.makedirs(f"{HERE}/replication", exist_ok=True); np.savez_compressed(f"{HERE}/replication/acil_{tag}.npz", ids=ph, found=found, reid=nn)
os.makedirs(f"{HERE}/replication", exist_ok=True); json.dump(row, open(f"{HERE}/replication/acil_{tag}.json", "w"), indent=1); print(json.dumps(row), flush=True)
