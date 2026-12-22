"""Gradient descent on the two main settings of the paper. The baseline is given n and starts from non-private images.
python3 gd.py <acil|stsa> <match|white> <lr> <seed> <budget_s>
match: || Phi(Z)'Phi(Z) - C ||_F^2 / ||C||_F^2.  white: Phi(Z) must be an orthogonal mix of the span basis: || M M' - I ||^2 / n + off-span share."""
import os, sys, json, time
T = os.environ.get("T", "3"); os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = T
import numpy as np, torch; torch.set_num_threads(int(T)); torch.set_default_dtype(torch.float32 if os.environ.get("F32") else torch.float64)
kind, mode, lr, seed, budget = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
A = os.path.expanduser("~/.local/share/algeo-audit"); r = np.random.default_rng(seed); n = int(os.environ.get("N", 200))
if kind == "acil":                                       # the one-class phase of Table I, gamma = 10; start: other training images of that class
    z = np.load(f"{A}/controls/paper_t4.npz", allow_pickle=False); E, ph, P, C = z["E"], z["ph"], z["G"], z["C"]; R0 = None
    if mode == "whiteS": R0 = z["R0"]; C = R0 @ np.linalg.solve(z["R1"], R0 - z["R1"]); C = (C + C.T) / 2   # the coordinates R0 phi of the paper
    y = np.load(f"{A}/controls/y.npy", allow_pickle=False); start = E[r.choice(np.setdiff1d(np.where(y == y[ph[0]])[0], ph), n, replace=False)]
else:                                                    # the draw of rand_photo_n200_s31, float32; start: CIFAR-100 test photos
    import glob; b = os.path.dirname(glob.glob(f"{A}/**/emb_r18_0.npy", recursive=True)[0]); E = np.concatenate([np.load(f"{b}/emb_r18_{i}.npy", allow_pickle=False) for i in range(4)]).astype(float)
    ids = os.environ.get("IDS"); ph = np.load(ids, allow_pickle=False)["ids"] if ids else np.random.default_rng(31).choice(len(E), n, replace=False); n = len(ph); P = np.random.default_rng(121 if ids else 131).standard_normal((512, 5000)); p = np.maximum(E[ph] @ P, 0).astype(np.float32); C = (p.T @ p).astype(float); C = (C + C.T) / 2
    pub = np.load(f"{b}/emb_r18_test.npy", allow_pickle=False).astype(float); start = pub[r.choice(len(pub), n, replace=False)]
w, V = np.linalg.eigh(C); w, V = w[-n:], V[:, -n:]; s = float(np.sqrt((E[:2000] ** 2).mean())); Pt, Vt, wt = (torch.tensor(q, dtype=torch.get_default_dtype()) for q in (P * s, V, w)); Rt = torch.tensor(R0, dtype=torch.get_default_dtype()) if mode == 'whiteS' else None; cn = float((wt ** 2).sum())
Z = torch.tensor(start / s, dtype=torch.get_default_dtype(), requires_grad=True); opt = torch.optim.Adam([Z], lr=lr); t0 = time.time(); k, nxt, log = 0, 100, []
def loss():
    H = torch.relu(Z @ Pt)
    if Rt is not None: H = H @ Rt
    a = H @ Vt
    if mode == "match": return ((H @ H.T).pow(2).sum() - 2 * (a * a * wt).sum() + cn) / cn
    M = a / wt.sqrt(); return (M @ M.T - torch.eye(n)).pow(2).sum() / n + (H.pow(2).sum() - a.pow(2).sum()) / H.pow(2).sum()
def score():
    F = Z.detach().numpy().astype(float) * s; e = np.sqrt(np.maximum((F ** 2).sum(1)[:, None] + (E[ph] ** 2).sum(1)[None] - 2 * F @ E[ph].T, 0)) / np.linalg.norm(E[ph], axis=1); nn = ((F ** 2).sum(1)[:, None] + (E ** 2).sum(1)[None] - 2 * F @ E.T).argmin(1)
    return dict(below_1pct=len(set(e.argmin(1)[e.min(1) < .01].tolist())), below_10pct=len(set(e.argmin(1)[e.min(1) < .1].tolist())), reid=len(set(nn[np.isin(nn, ph)].tolist())), median_err=float(np.median(e.min(1))))
while (t := time.time() - t0) < budget:
    for g in opt.param_groups: g["lr"] = lr * .5 * (1 + np.cos(np.pi * t / budget)) + 1e-6
    opt.zero_grad(); l = loss(); l.backward(); opt.step(); k += 1
    if t > nxt: log.append(dict(t=round(t), it=k, loss=float(l.detach()), **score())); print(kind, mode, lr, log[-1], flush=True); nxt += 100
row = dict(setting=kind, mode=mode, lr=lr, seed=seed, n=n, iters=k, seconds=budget, loss=float(loss().detach()), **score(), threads=int(T), dtype=str(torch.get_default_dtype()), log=log); json.dump(row, open(f"gd_{kind}_{mode}_{lr}_n{n}_s{seed}{"_paper" if os.environ.get("IDS") else ""}.json", "w")); print("END", {q: v for q, v in row.items() if q != "log"}, flush=True)
