"""E9 — Rekonstruksi eksak data latih dari matriks autokorelasi (analytic learning).

Sub-eksperimen (python3 run.py <nama>):
  demo   : 100 citra privat (Fashion-MNIST), D=4096 → pulihkan dari C=ΦᵀΦ; simpan citra.
  sweep  : n ∈ {10,50,100,200,300}: keberhasilan & waktu serangan hibrida (LP + PALS).
  acil   : memori disimpan sbg R=(A+γI)^{-1} (ACIL); penyerang punya R_{k-1}, R_k (float64/float32).
  linear : kontrol fitur linear: C(X)=C(OX) → mustahil; ReLU memecah simetri rotasi.
  phase  : konfigurasi kecil (d=196, D=512): transisi fase di n* = D−d = 316 (+ σ_min orakel).
  noise  : pertahanan noise Gaussian pada C: kualitas rekonstruksi vs akurasi model.
Model fitur: φ(x)=ReLU(Gᵀx+c), G~N(0,1/d), c~N(0,0.25) — sama dengan E6.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attack import *

OUT = os.path.dirname(os.path.abspath(__file__))
GAMMA = 10.0


def data(pool=False):
    import torchvision
    tr = torchvision.datasets.FashionMNIST(os.path.join(os.path.dirname(OUT), "data"), train=True)
    te = torchvision.datasets.FashionMNIST(os.path.join(os.path.dirname(OUT), "data"), train=False)
    X = tr.data.numpy().astype(np.float64) / 255.0
    Xt = te.data.numpy().astype(np.float64) / 255.0
    if pool:                                        # 28×28 → 14×14 (rata-rata 2×2)
        X = X.reshape(-1, 14, 2, 14, 2).mean((2, 4)); Xt = Xt.reshape(-1, 14, 2, 14, 2).mean((2, 4))
    X = X.reshape(len(X), -1); Xt = Xt.reshape(len(Xt), -1)
    mu, sd = X.mean(), X.std()
    return (X - mu) / sd, tr.targets.numpy(), (Xt - mu) / sd, te.targets.numpy(), mu, sd


def featmap(d, D, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((d, D)) / np.sqrt(d), rng.standard_normal(D) * 0.5


def gram(X, G, c, bs=4000):
    C = np.zeros((G.shape[1], G.shape[1]))
    for i in range(0, len(X), bs):
        F = features(X[i:i + bs], G, c); C += F.T @ F
    return C


def summarize(Xs, found, st):
    err, idx = match(Xs, found)
    exact = err < 1e-6
    return dict(n=len(Xs), recovered=int(len(set(idx[exact].tolist()))), verified=len(found),
                wrong_verified=int((~exact).sum()), max_err_exact=float(err[exact].max()) if exact.any() else None,
                median_err=float(np.median(err)) if len(err) else None, **st)


def save(name, obj):
    json.dump(obj, open(os.path.join(OUT, f"results_{name}.json"), "w"), indent=2)


def exp_demo():
    X, y, *_ , mu, sd = data()
    G, c = featmap(784, 4096)
    rng = np.random.default_rng(42)
    idx = np.concatenate([rng.choice(np.where(y == k)[0], 10, replace=False) for k in range(10)])
    Xs = X[idx]
    C = gram(Xs, G, c)
    found, st = peel_hybrid(C, G, c, rng=np.random.default_rng(1), verbose=True)
    r = summarize(Xs, found, st)
    err, mi = match(Xs, found)
    order = np.argsort(mi)
    np.savez_compressed(os.path.join(OUT, "demo_images.npz"), original=Xs * sd + mu,
                        recovered=np.array(found)[order] * sd + mu, matched_idx=mi[order], labels=y[idx])
    print("demo", r); save("demo", r)


def exp_sweep():
    X, y, *_ = data()
    G, c = featmap(784, 4096)
    rows = []
    for n in [10, 50, 100, 200, 300]:
        Xs = X[np.random.default_rng(n).choice(len(X), n, replace=False)]
        found, st = peel_hybrid(gram(Xs, G, c), G, c, rng=np.random.default_rng(1), time_budget=1800, verbose=True)
        rows.append(summarize(Xs, found, st)); print("sweep", rows[-1], flush=True)
        save("sweep", rows)


def exp_acil():
    X, y, *_ = data()
    G, c = featmap(784, 4096)
    base = np.where(y < 5)[0]                          # fase 0: kelas 0–4 (≈30.000 citra)
    rng = np.random.default_rng(7)
    ph = np.concatenate([rng.choice(np.where(y == k)[0], 20, replace=False) for k in range(5, 10)])  # fase 1: 100 citra
    t = time.time(); A0 = gram(X[base], G, c); Xs = X[ph]; dA = gram(Xs, G, c); tg = time.time() - t
    I = np.eye(4096)
    res = {"n_base": int(len(base)), "n_phase": int(len(ph)), "t_gram": tg,
           "cond_A0": float(np.linalg.cond(A0 + GAMMA * I))}
    R0 = np.linalg.inv(A0 + GAMMA * I); R1 = np.linalg.inv(A0 + dA + GAMMA * I)   # memori ACIL (Pers. 8)
    for prec in ["float64", "float32"]:
        r0, r1 = R0.astype(prec).astype(np.float64), R1.astype(prec).astype(np.float64)
        t = time.time()
        dA_hat = np.linalg.inv(r1) - np.linalg.inv(r0)           # penyerang: selisih dua snapshot
        rel = float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA))
        found, st = peel_hybrid(dA_hat, G, c, rng=np.random.default_rng(1), verbose=True,
                                span_tol=1e-4 if prec == "float32" else 1e-6,
                                cert_tol=1e-3 if prec == "float32" else 1e-6)
        st["t_invert"] = time.time() - t - st["time"]
        r = summarize(Xs, found, st); r["dA_rel_error"] = rel
        err, _ = match(Xs, found); r["err_quantiles"] = [float(q) for q in np.quantile(err, [0, .5, .9, 1])] if len(err) else None
        res[prec] = r; print("acil", prec, r, flush=True)
    save("acil", res)


def exp_linear():
    X, y, *_ = data()
    G, c = featmap(784, 4096)
    rng = np.random.default_rng(3)
    Xs = X[rng.choice(len(X), 50, replace=False)]
    O, _ = np.linalg.qr(rng.standard_normal((50, 50)))        # matriks ortogonal acak
    Xo = O @ Xs                                                 # 50 "citra hantu" (campuran)
    lin = lambda Z: (Z @ G).T @ (Z @ G)
    relu = lambda Z: gram(Z, G, c)
    res = dict(linear_rel_diff=float(np.linalg.norm(lin(Xs) - lin(Xo)) / np.linalg.norm(lin(Xs))),
               relu_rel_diff=float(np.linalg.norm(relu(Xs) - relu(Xo)) / np.linalg.norm(relu(Xs))),
               ghost_min_dist=float(match(Xs, list(Xo))[0].min()))
    np.savez_compressed(os.path.join(OUT, "linear_ghosts.npz"), original=Xs[:10], ghost=Xo[:10])
    print("linear", res); save("linear", res)


def exp_phase():
    X, y, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    rows = []
    for n in [50, 100, 150, 200, 250, 280, 300, 316, 330, 360, 400, 450]:
        Xs = X[np.random.default_rng(1000 + n).choice(len(X), n, replace=False)]
        Phi = features(Xs, G, c)
        # orakel: σ_min [Ĝ_P | V] (kolom dinormalisasi) untuk 8 sampel
        V, _ = np.linalg.qr(Phi.T)
        smin = []
        for i in range(8):
            P = (Xs[i] @ G + c) > 0
            Gh = np.zeros((D, d)); Gh[P] = G[:, P].T
            M = np.hstack([Gh, V]); M /= np.linalg.norm(M, axis=0) + 1e-300
            s = np.linalg.svd(M, compute_uv=False)
            smin.append(float(s[-1]) if M.shape[1] <= D else 0.0)
        found, st = peel_hybrid(Phi.T @ Phi, G, c, rng=np.random.default_rng(1), time_budget=600, max_fail=60)
        r = summarize(Xs, found, st); r["sigma_min_oracle"] = float(np.median(smin))
        r["zeros_per_sample"] = float((Phi == 0).sum(1).mean()); r["active_per_sample"] = float((Phi > 0).sum(1).mean())
        rows.append(r); print("phase", {k: r[k] for k in ["n", "recovered", "wrong_verified", "remaining_rank", "sigma_min_oracle", "time"]}, flush=True)
        save("phase", rows)


def exp_noise():
    X, y, Xt, yt, *_ = data()
    G, c = featmap(784, 4096)
    rng = np.random.default_rng(11)
    Xs = X[rng.choice(len(X), 50, replace=False)]
    C = gram(Xs, G, c)
    s1 = float(np.median((features(Xs, G, c) ** 2).sum(1)))     # ||φ||^2 tipikal (≈ sensitivitas 1 sampel)
    Cfull = gram(X, G, c); Y = np.eye(10)[y]
    Q = np.zeros((4096, 10))
    for i in range(0, len(X), 4000):
        Q += features(X[i:i + 4000], G, c).T @ Y[i:i + 4000]
    Ft = features(Xt, G, c)
    rows = []
    for sig in [0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1]:
        E = np.random.default_rng(99).standard_normal((4096, 4096)) * sig * s1
        E = (E + E.T) / np.sqrt(2)
        W = np.linalg.solve(Cfull + E + GAMMA * np.eye(4096), Q)
        acc = float(((Ft @ W).argmax(1) == yt).mean())
        tol = max(1e-8, 1e3 * sig)
        found, st = peel_hybrid(C + E, G, c, rng=np.random.default_rng(1), time_budget=600, max_fail=20,
                                span_tol=tol, cert_tol=tol)
        err, idx = match(Xs, found)
        rows.append(dict(sigma_rel=sig, acc=acc, verified=len(found), rank_est=st["rank"],
                         n_err_lt_1e6=int(len(set(idx[err < 1e-6].tolist()))),
                         n_err_lt_1e2=int(len(set(idx[err < 1e-2].tolist()))),
                         n_err_lt_1e1=int(len(set(idx[err < 1e-1].tolist()))),
                         median_err=float(np.median(err)) if len(err) else None, time=st["time"]))
        print("noise", rows[-1], flush=True); save("noise", rows)


def exp_acil_embed():
    """Setia arsitektur ACIL: backbone dibekukan → embedding 64-d (≥0) → buffer ReLU(W_fe^T f) TANPA bias.
    Memori R_k=(ΣA+γI)^{-1}; penyerang punya R_0 (setelah fase dasar) dan R_1 (setelah fase 1)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    from scipy.linalg import cho_factor, cho_solve
    X, y, Xt, yt, mu, sd = data()
    torch.manual_seed(0)
    base = np.where(y < 5)[0]                                   # fase 0: kelas 0–4 (base training via BP)
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
    head = nn.Linear(64, 5)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
    Xb = torch.tensor(X[base], dtype=torch.float32); yb = torch.tensor(y[base]).long()
    for ep in range(5):
        perm = torch.randperm(len(Xb))
        for i in range(0, len(Xb), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(head(net(Xb[idx])), yb[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Femb = net(torch.tensor(X, dtype=torch.float32)).double().numpy()       # 60000×64, ≥ 0
    D = 2048
    Wfe = np.random.default_rng(0).standard_normal((64, D))                     # buffer acak normal, tanpa bias
    A0 = gram(Femb[base], Wfe, None)
    rng = np.random.default_rng(7)
    ph = rng.choice(np.where(y == 5)[0], 200, replace=False)                    # fase 1: 1 kelas baru, 200 sampel
    Fs = Femb[ph]; dA = gram(Fs, Wfe, None)
    res = {"D": D, "d_embed": 64, "n_phase": 200, "dead_units": int((Femb[base].max(0) == 0).sum()),
           "embed_zero_frac": float((Fs == 0).mean())}
    I = np.eye(D)
    for gamma in [10.0, 0.1]:
        R0 = np.linalg.inv(A0 + gamma * I); R1 = np.linalg.inv(A0 + dA + gamma * I)
        R0 = (R0 + R0.T) / 2; R1 = (R1 + R1.T) / 2
        out = {"cond": float(np.linalg.cond(A0 + gamma * I))}
        for how in ["naive_inv", "solve"]:
            if how == "naive_inv":
                dA_hat = np.linalg.inv(R1) - np.linalg.inv(R0)
            else:                                                               # ΔA = R1^{-1}(R0−R1)R0^{-1}
                S = R0 - R1
                c0, c1 = cho_factor(R0), cho_factor(R1)
                dA_hat = cho_solve(c1, cho_solve(c0, S.T).T)
            dA_hat = (dA_hat + dA_hat.T) / 2
            rel = float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA))
            found, st = peel_hybrid(dA_hat, Wfe, None, rng=np.random.default_rng(1), time_budget=900,
                                    span_tol=1e-5, cert_tol=1e-5)
            err, idx = match(Fs, found)
            # re-identifikasi: tetangga terdekat embedding hasil rekonstruksi di antara SEMUA 60.000 embedding latih
            reid = 0
            if found:
                Fh = np.array(found)
                dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
                nn_idx = dd.argmin(1)
                reid = int(len(set(nn_idx[np.isin(nn_idx, ph)].tolist())))
            out[how] = dict(dA_rel_error=rel, rank_est=st["rank"], verified=len(found),
                            exact=int(len(set(idx[err < 1e-6].tolist()))) if len(err) else 0,
                            close_1pct=int(len(set(idx[err < 1e-2].tolist()))) if len(err) else 0,
                            reidentified=reid, time=st["time"], via_lp=st["via_lp"], via_pals=st["via_pals"],
                            median_err=float(np.median(err)) if len(err) else None)
            print("acil_embed", gamma, how, out[how], flush=True)
        res[f"gamma_{gamma}"] = out
        save("acil_embed", res)


def exp_phase2():
    """Sama persis dengan 'phase' (sampel & peta fitur identik), tetapi pencari = LCP/SLA + poles PALS.
    Argumen opsional: init ∈ {vertex, random, public} (default vertex)."""
    kind = sys.argv[2] if len(sys.argv) > 2 else "vertex"
    X, y, Xt, yt, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    init = None
    if kind == "random":
        init = lambda r: r.random(D) < 0.5
    elif kind == "public":
        init = lambda r: (Xt[r.integers(len(Xt))] @ G + c) > 0
    grid = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [50, 100, 150, 200, 250, 280, 300, 316, 330, 360]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 7200          # anggaran waktu per n (detik)
    maxf = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    name = f"phase2_{kind}" + (f"_n{'-'.join(map(str, grid))}_b{budget:g}_f{maxf}" if len(sys.argv) > 4 else "")
    rows = []
    for n in grid:
        Xs = X[np.random.default_rng(1000 + n).choice(len(X), n, replace=False)]
        Phi = features(Xs, G, c)
        found, st = peel_lcp(Phi.T @ Phi, G, c, rng=np.random.default_rng(1), init=init, time_budget=budget,
                             max_fail=maxf, verbose=True)
        r = summarize(Xs, found, st); r["init"] = kind
        r.update(budget=budget, max_fail=maxf, stop=_stop_reason(st, budget))
        rows.append(r); print("phase2", {k: r[k] for k in ["n", "recovered", "wrong_verified", "remaining_rank",
                                                            "via_lp", "via_sla", "rejected", "time", "stop"]}, flush=True)
        save(name, rows)


def exp_phase_sla():
    """Per-percobaan (tanpa deflasi), konfigurasi sama dgn 'phase': K percobaan SLA dari pola vertex-LP.
    Hitung: sampel asli / solusi komplementer 'terverifikasi' tapi salah / gagal. Prediksi: silang di n*=D−d=316."""
    X, y, Xt, yt, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    kind = sys.argv[3] if len(sys.argv) > 3 else "vertex"          # vertex (tanpa prior) | public (citra publik)
    grid = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [50, 100, 150, 200, 250, 280, 300, 316, 330, 360, 400]
    rows = []
    for n in grid:
        Xs = X[np.random.default_rng(1000 + n).choice(len(X), n, replace=False)]
        Phi = features(Xs, G, c)
        V, L = subspace(Phi.T @ Phi)
        rng = np.random.default_rng(2)
        r = dict(n=n, K=K, init=kind, true=0, wrong=0, failed=0, distinct=0, cert_true=[], cert_wrong=[], err_wrong=[], t=[])
        hit = set()
        for k in range(K):
            t1 = time.time()
            if kind == "public":
                P0 = (Xt[rng.integers(len(Xt))] @ G + c) > 0
            else:
                a0 = lp_vertex(V, rng); P0 = (V @ a0) > 0
            xs, w, f, it = sla(~P0, V, G, c)
            if xs is None or f > 1e-6:
                r["failed"] += 1; r["t"].append(time.time() - t1); continue
            x, phi, resid, _ = pals(w > 1e-9 * w.max(), V, G, c, iters=5)
            r["t"].append(time.time() - t1)
            if resid > 1e-8:
                r["failed"] += 1; continue
            q = float(np.sum((V.T @ phi) ** 2 / L))                  # φᵀC⁺φ (=1 utk sampel asli)
            e = np.linalg.norm(Xs - x, axis=1) / np.linalg.norm(Xs, axis=1)
            if e.min() < 1e-6:
                r["true"] += 1; hit.add(int(e.argmin())); r["cert_true"].append(q)
            else:
                r["wrong"] += 1; r["cert_wrong"].append(q); r["err_wrong"].append(float(e.min()))
        r["distinct"] = len(hit); r["t"] = float(np.mean(r["t"]))
        rows.append(r)
        print("phase_sla", kind, {k: r[k] for k in ["n", "true", "wrong", "failed", "distinct", "t"]}, flush=True)
        tag = sys.argv[5] if len(sys.argv) > 5 else ""
        save(("phase_sla" if kind == "vertex" else f"phase_sla_{kind}") + tag, rows)


def exp_noise2():
    """Pertahanan noise vs serangan TAHAN-NOISE (rank Weyl + SLA bertoleransi + poles LS).
    Konfigurasi kecil d=196, D=512, n=50. Noise simetris Gaussian σ = σ_rel·median‖φ‖² (≈ sensitivitas 1 sampel);
    rentang sampai skala DP (Analyze Gauss: σ ≈ Δ·sqrt(2 ln(1.25/δ))/ε ≈ 4.8Δ utk ε=1, δ=1e-5)."""
    X, y, Xt, yt, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    rng = np.random.default_rng(11)
    Xs = X[rng.choice(len(X), 50, replace=False)]
    Fs = features(Xs, G, c)
    C = Fs.T @ Fs
    s1 = float(np.median((Fs ** 2).sum(1)))
    Cfull = gram(X, G, c); Y = np.eye(10)[y]
    Q = np.zeros((D, 10))
    for i in range(0, len(X), 4000):
        Q += features(X[i:i + 4000], G, c).T @ Y[i:i + 4000]
    Ft = features(Xt, G, c)
    smax = float(max((features(X[i:i + 4000], G, c) ** 2).sum(1).max() for i in range(0, len(X), 4000)))
    rows = []
    for sig in [0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
        E = np.random.default_rng(99).standard_normal((D, D)) * sig * s1
        E = (E + E.T) / np.sqrt(2)
        W = np.linalg.solve(Cfull + E + GAMMA * np.eye(D), Q)
        acc = float(((Ft @ W).argmax(1) == yt).mean())
        lam = np.linalg.eigvalsh(C + E)
        floor = max(-lam.min(), 1e-13 * lam.max())
        sigl = lam[lam > 3 * floor]
        eta = floor / sigl.min() if len(sigl) else 1.0              # sudut Davis–Kahan (estimasi penyerang)
        tol = float(min(0.2, max(1e-8, 10 * eta)))
        found, st = peel_lcp(C + E, G, c, rng=np.random.default_rng(1), rank="weyl", time_budget=400, max_fail=12,
                             f_tol=max(1e-6, tol), span_tol=tol, cert_tol=max(1e-8, tol))
        err, idx = match(Xs, found)
        row = dict(sigma_rel=sig, sigma_over_maxnorm=sig * s1 / smax, acc=acc, rank_est=st["rank"], eta=float(eta),
                   tol=tol, verified=len(found),
                   n_err_lt_1e6=int(len(set(idx[err < 1e-6].tolist()))),
                   n_err_lt_1e2=int(len(set(idx[err < 1e-2].tolist()))),
                   n_err_lt_1e1=int(len(set(idx[err < 1e-1].tolist()))),
                   wrong_gt_1e1=int((err >= 1e-1).sum()),
                   median_err=float(np.median(err)) if len(err) else None, time=st["time"])
        rows.append(row); print("noise2", row, flush=True); save("noise2", rows)


def exp_acil_embed2():
    """Seperti acil_embed (setia ACIL: embedding ≥0 64-d, buffer ReLU tanpa bias, D=2048, memori invers R),
    tetapi serangan TAHAN-NOISE: ΔA lewat rumus Cholesky-solve, rank Weyl, SLA homogen bertoleransi + poles."""
    import torch, torch.nn as nn, torch.nn.functional as F
    from scipy.linalg import cho_factor, cho_solve
    X, y, Xt, yt, mu, sd = data()
    torch.manual_seed(0)
    base = np.where(y < 5)[0]
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
    head = nn.Linear(64, 5)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
    Xb = torch.tensor(X[base], dtype=torch.float32); yb = torch.tensor(y[base]).long()
    for ep in range(5):
        perm = torch.randperm(len(Xb))
        for i in range(0, len(Xb), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(head(net(Xb[idx])), yb[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Femb = net(torch.tensor(X, dtype=torch.float32)).double().numpy()
    D = 2048
    Wfe = np.random.default_rng(0).standard_normal((64, D))
    A0 = gram(Femb[base], Wfe, None)
    ph = np.random.default_rng(7).choice(np.where(y == 5)[0], 200, replace=False)
    Fs = Femb[ph]; dA = gram(Fs, Wfe, None)
    I = np.eye(D)
    res = {"D": D, "n_phase": 200, "rows": []}
    for gamma in [10.0, 1.0, 0.1]:
        R0 = np.linalg.inv(A0 + gamma * I); R1 = np.linalg.inv(A0 + dA + gamma * I)
        R0 = (R0 + R0.T) / 2; R1 = (R1 + R1.T) / 2
        c0, c1 = cho_factor(R0), cho_factor(R1)
        dA_hat = cho_solve(c1, cho_solve(c0, (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
        lam = np.linalg.eigvalsh(dA_hat); lt = np.linalg.eigvalsh(dA)
        floor = max(-lam.min(), 1e-13 * lam.max())
        sigl = lam[lam > 3 * floor]
        eta = floor / sigl.min() if len(sigl) else 1.0
        tol = float(min(0.2, max(1e-8, 10 * eta)))
        found, st = peel_lcp(dA_hat, Wfe, None, rng=np.random.default_rng(1), rank="weyl", time_budget=900,
                             max_fail=20, f_tol=max(1e-6, tol), span_tol=tol, cert_tol=max(1e-8, tol))
        err, idx = match(Fs, found)
        reid = 0
        if found:
            Fh = np.array(found)
            dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
            nn_idx = dd.argmin(1)
            reid = int(len(set(nn_idx[np.isin(nn_idx, ph)].tolist())))
        row = dict(gamma=gamma, cond=float(np.linalg.cond(A0 + gamma * I)),
                   dA_rel_error=float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA)),
                   true_lambda_ratio=float(lt[-200] / lt[-1]), floor_rel=float(floor / lam.max()),
                   rank_weyl=st["rank"], eta=float(eta), tol=tol, verified=len(found),
                   exact=int(len(set(idx[err < 1e-6].tolist()))), lt_1pct=int(len(set(idx[err < 1e-2].tolist()))),
                   lt_10pct=int(len(set(idx[err < 1e-1].tolist()))), reidentified=reid,
                   median_err=float(np.median(err)) if len(err) else None, time=st["time"],
                   via_lp=st["via_lp"], via_sla=st["via_sla"])
        res["rows"].append(row); print("acil_embed2", row, flush=True); save("acil_embed2", res)


def exp_acil_embed3():
    """ACIL setia (sama dgn acil_embed2, γ=10) — variasi komposisi fase: kapan memori invers float64 masih bocor?
    (a) 1 kelas n=50, (b) 5 kelas n=200 (40/kelas), (c) 5 kelas n=50 (10/kelas)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    from scipy.linalg import cho_factor, cho_solve
    X, y, Xt, yt, mu, sd = data()
    torch.manual_seed(0)
    base = np.where(y < 5)[0]
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
    head = nn.Linear(64, 5)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
    Xb = torch.tensor(X[base], dtype=torch.float32); yb = torch.tensor(y[base]).long()
    for ep in range(5):
        perm = torch.randperm(len(Xb))
        for i in range(0, len(Xb), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(head(net(Xb[idx])), yb[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Femb = net(torch.tensor(X, dtype=torch.float32)).double().numpy()
    D, gamma = 2048, 10.0
    Wfe = np.random.default_rng(0).standard_normal((64, D))
    A0 = gram(Femb[base], Wfe, None)
    I = np.eye(D)
    R0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2
    c0 = cho_factor(R0)
    r7 = np.random.default_rng(7)
    configs = {"1kelas_n50": r7.choice(np.where(y == 5)[0], 50, replace=False),
               "5kelas_n200": np.concatenate([r7.choice(np.where(y == k)[0], 40, replace=False) for k in range(5, 10)]),
               "5kelas_n50": np.concatenate([r7.choice(np.where(y == k)[0], 10, replace=False) for k in range(5, 10)])}
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(configs)
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 700
    outname = "acil_embed3" if len(sys.argv) <= 2 else "acil_embed3_long"
    res = {"D": D, "gamma": gamma, "cond": float(np.linalg.cond(A0 + gamma * I)), "budget": budget, "rows": []}
    for name, ph in [(k, v) for k, v in configs.items() if k in only]:
        Fs = Femb[ph]; dA = gram(Fs, Wfe, None); n = len(ph)
        R1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2
        dA_hat = cho_solve(cho_factor(R1), cho_solve(c0, (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
        lam = np.linalg.eigvalsh(dA_hat); lt = np.linalg.eigvalsh(dA)
        floor = max(-lam.min(), 1e-13 * lam.max())
        sigl = lam[lam > 3 * floor]
        eta = floor / sigl.min() if len(sigl) else 1.0
        tol = float(min(0.2, max(1e-8, 10 * eta)))
        found, st = peel_lcp(dA_hat, Wfe, None, rng=np.random.default_rng(1), rank="weyl", time_budget=budget,
                             max_fail=15 if budget <= 700 else 60, f_tol=max(1e-6, tol), span_tol=tol,
                             cert_tol=max(1e-8, tol), verbose=budget > 700)
        err, idx = match(Fs, found)
        reid = 0
        if found:
            Fh = np.array(found)
            dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
            nn_idx = dd.argmin(1)
            reid = int(len(set(nn_idx[np.isin(nn_idx, ph)].tolist())))
        row = dict(config=name, n=n, dA_rel_error=float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA)),
                   true_lambda_ratio=float(lt[-n] / lt[-1]), floor_rel=float(floor / lam.max()), rank_weyl=st["rank"],
                   eta=float(eta), tol=tol, verified=len(found), exact=int(len(set(idx[err < 1e-6].tolist()))),
                   lt_1pct=int(len(set(idx[err < 1e-2].tolist()))), lt_10pct=int(len(set(idx[err < 1e-1].tolist()))),
                   reidentified=reid, median_err=float(np.median(err)) if len(err) else None, time=st["time"],
                   rej_sla=st["rej_sla"], rej_span=st["rej_span"], rej_cert=st["rej_cert"], via_lp=st["via_lp"],
                   via_sla=st["via_sla"], remaining_rank=st["remaining_rank"])
        res["rows"].append(row); print("acil_embed3", row, flush=True); save(outname, res)


def exp_noise2_acc():
    """Akurasi di bawah noise (σ & E identik dgn noise2) dengan regularisasi pilihan PEMBELA:
    γ ∈ {10, 1·‖E‖, 3·‖E‖, 10·‖E‖, 30·‖E‖} dipilih pada split validasi (5000 terakhir data latih); lapor akurasi test.
    Juga dilaporkan akurasi dengan γ=10 tetap (seperti noise2) dan dengan proyeksi PSD (klip eigenvalue negatif)."""
    X, y, Xt, yt, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    rng = np.random.default_rng(11)
    Xs = X[rng.choice(len(X), 50, replace=False)]
    s1 = float(np.median((features(Xs, G, c) ** 2).sum(1)))
    tr, va = np.arange(55000), np.arange(55000, 60000)
    Ctr = gram(X[tr], G, c); Y = np.eye(10)[y]
    Q = np.zeros((D, 10))
    for i in range(0, 55000, 5000):
        Q += features(X[i:i + 5000], G, c).T @ Y[i:i + 5000]
    Fva, Ft = features(X[va], G, c), features(Xt, G, c)
    acc = lambda W, F, yy: float(((F @ W).argmax(1) == yy).mean())
    rows = []
    for sig in [0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
        E = np.random.default_rng(99).standard_normal((D, D)) * sig * s1
        E = (E + E.T) / np.sqrt(2)
        nE = float(np.abs(np.linalg.eigvalsh(E)).max()) if sig > 0 else 0.0
        cands = sorted(set([GAMMA] + ([k * nE for k in (1, 3, 10, 30)] if nE > 0 else [])))
        best = None
        for g in cands:
            W = np.linalg.solve(Ctr + E + g * np.eye(D), Q)
            v = acc(W, Fva, y[va])
            if best is None or v > best[0]:
                best = (v, g, W)
        Wfix = np.linalg.solve(Ctr + E + GAMMA * np.eye(D), Q)
        lam, U = np.linalg.eigh(Ctr + E); Cpsd = (U * np.maximum(lam, 0)) @ U.T
        Wpsd = np.linalg.solve(Cpsd + GAMMA * np.eye(D), Q)
        row = dict(sigma_rel=sig, normE_over_s1=nE / s1, gamma_chosen=best[1], acc_val=best[0],
                   acc_test_tuned=acc(best[2], Ft, yt), acc_test_fixed=acc(Wfix, Ft, yt), acc_test_psd=acc(Wpsd, Ft, yt))
        rows.append(row); print("noise2_acc", row, flush=True); save("noise2_acc", rows)


def _stop_reason(st, budget):
    if st["remaining_rank"] == 0:
        return "selesai (rank habis)"
    if st["time"] >= budget:
        return "batas waktu"
    return "gagal beruntun"


def _account(nn_idx, private):
    """Per kandidat (urut ditemukan): benar-baru / duplikat / salah tunjuk (tetangga terdekat bukan sampel privat)."""
    seen, kind = set(), []
    for j in nn_idx.tolist():
        if j not in private:
            kind.append("salah")
        elif j in seen:
            kind.append("duplikat")
        else:
            kind.append("benar"); seen.add(j)
    return kind


def exp_acil_long():
    """Verifikasi TANPA batas waktu ketat (ACIL setia): python3 run.py acil_long <config> <gamma> [budget_s] [max_fail].
    config ∈ {1kelas_n200 (fase sama dgn acil_embed2), 5kelas_n200 (fase sama dgn acil_embed3)}.
    Menyimpan SETIAP kandidat: benar / duplikat / salah tunjuk + alasan berhenti."""
    import torch, torch.nn as nn, torch.nn.functional as F
    from scipy.linalg import cho_factor, cho_solve
    cfg, gamma = sys.argv[2], float(sys.argv[3])
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 10800
    maxf = int(sys.argv[5]) if len(sys.argv) > 5 else 60
    X, y, Xt, yt, mu, sd = data()
    torch.manual_seed(0)
    base = np.where(y < 5)[0]
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
    head = nn.Linear(64, 5)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
    Xb = torch.tensor(X[base], dtype=torch.float32); yb = torch.tensor(y[base]).long()
    for ep in range(5):
        perm = torch.randperm(len(Xb))
        for i in range(0, len(Xb), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(head(net(Xb[idx])), yb[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Femb = net(torch.tensor(X, dtype=torch.float32)).double().numpy()
    D = 2048
    Wfe = np.random.default_rng(0).standard_normal((64, D))
    A0 = gram(Femb[base], Wfe, None)
    if cfg == "1kelas_n200":
        ph = np.random.default_rng(7).choice(np.where(y == 5)[0], 200, replace=False)
    elif cfg == "5kelas_n200":
        r7 = np.random.default_rng(7)
        r7.choice(np.where(y == 5)[0], 50, replace=False)          # urutan undian sama dgn acil_embed3
        ph = np.concatenate([r7.choice(np.where(y == k)[0], 40, replace=False) for k in range(5, 10)])
    else:
        raise SystemExit(f"config tidak dikenal: {cfg}")
    Fs = Femb[ph]; dA = gram(Fs, Wfe, None); n = len(ph)
    I = np.eye(D)
    R0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2
    R1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2
    dA_hat = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
    lam = np.linalg.eigvalsh(dA_hat); lt = np.linalg.eigvalsh(dA)
    floor = max(-lam.min(), 1e-13 * lam.max())
    sigl = lam[lam > 3 * floor]
    eta = floor / sigl.min() if len(sigl) else 1.0
    tol = float(min(0.2, max(1e-8, 10 * eta)))
    found, st = peel_lcp(dA_hat, Wfe, None, rng=np.random.default_rng(1), rank="weyl", time_budget=budget,
                         max_fail=maxf, f_tol=max(1e-6, tol), span_tol=tol, cert_tol=max(1e-8, tol), verbose=True)
    tag = f"{cfg}_g{gamma:g}"
    np.savez_compressed(os.path.join(OUT, f"raw_acil_long_{tag}.npz"), found=np.array(found), phase=ph,
                        stats=json.dumps(st, default=str))                      # simpan dulu sebelum evaluasi
    err, idx = match(Fs, found)
    row = dict(config=cfg, gamma=gamma, n=n, budget=budget, max_fail=maxf, cond=float(np.linalg.cond(A0 + gamma * I)),
               dA_rel_error=float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA)),
               true_lambda_ratio=float(lt[-n] / lt[-1]), floor_rel=float(floor / lam.max()), rank_weyl=st["rank"],
               eta=float(eta), tol=tol, verified=len(found), time=st["time"], stop=_stop_reason(st, budget),
               remaining_rank=st["remaining_rank"], rej_sla=st["rej_sla"], rej_span=st["rej_span"],
               rej_cert=st["rej_cert"], via_lp=st["via_lp"], via_sla=st["via_sla"])
    if found:
        Fh = np.array(found)
        dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
        nn_idx = dd.argmin(1)
        kind = _account(nn_idx, set(ph.tolist()))
        row.update(cand_benar=kind.count("benar"), cand_duplikat=kind.count("duplikat"), cand_salah=kind.count("salah"),
                   reidentified=kind.count("benar"), precision=kind.count("benar") / len(kind),
                   lt_1pct=int(len(set(idx[err < 1e-2].tolist()))), lt_10pct=int(len(set(idx[err < 1e-1].tolist()))),
                   median_err=float(np.median(err)))
        np.savez_compressed(os.path.join(OUT, f"cands_acil_long_{tag}.npz"), found=Fh, nn_idx=nn_idx, kind=np.array(kind),
                            err_to_nearest_private=err, nearest_private=ph[idx], phase=ph)
    else:
        row.update(cand_benar=0, cand_duplikat=0, cand_salah=0, reidentified=0, precision=None, lt_1pct=0, lt_10pct=0,
                   median_err=None)
    print("acil_long", row, flush=True); save(f"acil_long_{tag}", row)


def exp_acil_max():
    """Versi 'hasil maksimal' (Kaggle): python3 run.py acil_max <config> <gamma> [max_fail] [budget_s] [tolcap] [resume_dir]
    Tanpa batas waktu praktis: anggaran per sesi (default 11 jam, batas sesi Kaggle 12 jam) + checkpoint tiap 15 menit,
    sehingga run bisa dilanjutkan di sesi baru (resume_dir = folder berisi base_/ckpt_ dari sesi sebelumnya).
    Disimpan juga embedding semua data latih (base_) agar kepercayaan penyerang (jarak NN ke-1 vs ke-2) bisa dianalisis."""
    import pickle
    cfg, gamma = sys.argv[2], float(sys.argv[3])
    maxf = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    budget = float(sys.argv[5]) if len(sys.argv) > 5 else 11 * 3600
    tolcap = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
    resume = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != "-" else None
    tag = f"{cfg}_g{gamma:g}" + ("" if tolcap == 0.2 else f"_tol{tolcap:g}")
    ck_dir = os.environ.get("E9_CKPT_DIR", OUT)
    base_name, ck_name = f"base_acilmax_{tag}.npz", f"ckpt_acilmax_{tag}.pkl"
    if resume:
        b = np.load(os.path.join(resume, base_name))
        Femb, ph, Wfe = b["Femb"], b["ph"], b["Wfe"]
        meta = json.loads(str(b["meta"]))
        state = pickle.load(open(os.path.join(resume, ck_name), "rb"))
        dA_hat = None
        if os.path.abspath(resume) != os.path.abspath(ck_dir):
            shutil_copy = __import__("shutil").copy
            shutil_copy(os.path.join(resume, base_name), os.path.join(ck_dir, base_name))
        meta["sessions"] = meta.get("sessions", 1) + 1
    else:
        import torch, torch.nn as nn, torch.nn.functional as F
        from scipy.linalg import cho_factor, cho_solve
        X, y, Xt, yt, mu, sd = data()
        torch.manual_seed(0)
        base = np.where(y < 5)[0]
        net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        head = nn.Linear(64, 5)
        opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
        Xb = torch.tensor(X[base], dtype=torch.float32); yb = torch.tensor(y[base]).long()
        for ep in range(5):
            perm = torch.randperm(len(Xb))
            for i in range(0, len(Xb), 256):
                idx = perm[i:i + 256]
                loss = F.cross_entropy(head(net(Xb[idx])), yb[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            Femb = net(torch.tensor(X, dtype=torch.float32)).double().numpy()
        D = 2048
        Wfe = np.random.default_rng(0).standard_normal((64, D))
        A0 = gram(Femb[base], Wfe, None)
        if cfg == "1kelas_n200":
            ph = np.random.default_rng(7).choice(np.where(y == 5)[0], 200, replace=False)
        elif cfg == "5kelas_n200":
            r7 = np.random.default_rng(7)
            r7.choice(np.where(y == 5)[0], 50, replace=False)
            ph = np.concatenate([r7.choice(np.where(y == k)[0], 40, replace=False) for k in range(5, 10)])
        else:                                    # umum: 1kelas_n<N>[_s<seed>] / 5kelas_n<N>[_s<seed>] (seed bawaan 7)
            import re
            m = re.fullmatch(r"([15])kelas_n(\d+)(?:_s(\d+))?", cfg)
            if not m:
                raise SystemExit(f"config tidak dikenal: {cfg}")
            kls, N, sd = int(m[1]), int(m[2]), int(m[3]) if m[3] else 7
            rs = np.random.default_rng(sd)
            if kls == 1:
                ph = rs.choice(np.where(y == 5)[0], N, replace=False)
            else:
                ph = np.concatenate([rs.choice(np.where(y == k)[0], N // 5, replace=False) for k in range(5, 10)])
        Fs = Femb[ph]; dA = gram(Fs, Wfe, None); n = len(ph)
        I = np.eye(D)
        R0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2
        R1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2
        dA_hat = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
        lam = np.linalg.eigvalsh(dA_hat); lt = np.linalg.eigvalsh(dA)
        floor = max(-lam.min(), 1e-13 * lam.max())
        sigl = lam[lam > 3 * floor]
        eta = floor / sigl.min() if len(sigl) else 1.0
        tol = float(min(tolcap, max(1e-8, 10 * eta)))
        meta = dict(config=cfg, gamma=gamma, n=n, max_fail=maxf, budget_per_session=budget, tolcap=tolcap, tol=tol,
                    cond=float(np.linalg.cond(A0 + gamma * I)),
                    dA_rel_error=float(np.linalg.norm(dA_hat - dA) / np.linalg.norm(dA)),
                    true_lambda_ratio=float(lt[-n] / lt[-1]), floor_rel=float(floor / lam.max()), eta=float(eta),
                    sessions=1)
        np.savez_compressed(os.path.join(ck_dir, base_name), Femb=Femb, ph=ph, Wfe=Wfe, meta=json.dumps(meta))
        state = None

    def save_ckpt(sd):
        tmp = os.path.join(ck_dir, ck_name + ".tmp")
        pickle.dump(sd, open(tmp, "wb")); os.replace(tmp, os.path.join(ck_dir, ck_name))

    tol = meta["tol"]
    found, st = peel_lcp(dA_hat, Wfe, None, rng=np.random.default_rng(1), rank="weyl", time_budget=budget,
                         max_fail=maxf, f_tol=max(1e-6, tol), span_tol=tol, cert_tol=max(1e-8, tol), verbose=True,
                         state=state, checkpoint=save_ckpt, ckpt_every=900.0)
    n = int(meta["n"]); Fs = Femb[ph]
    stop = ("selesai (rank habis)" if st["remaining_rank"] == 0 else
            "gagal beruntun" if st["fails_at_end"] >= maxf else "batas waktu sesi (bisa dilanjutkan)")
    row = dict(meta, rank_weyl=st["rank"], verified=len(found), time=st["time"], session_time=st["session_time"],
               stop=stop, remaining_rank=st["remaining_rank"], rej_sla=st["rej_sla"], rej_span=st["rej_span"],
               rej_cert=st["rej_cert"], via_lp=st["via_lp"], via_sla=st["via_sla"])
    if found:
        Fh = np.array(found)
        dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
        nn2 = np.argsort(dd, axis=1)[:, :2]
        d1 = np.sqrt(np.maximum(dd[np.arange(len(Fh)), nn2[:, 0]], 0))
        d2 = np.sqrt(np.maximum(dd[np.arange(len(Fh)), nn2[:, 1]], 0))
        kind = _account(nn2[:, 0], set(ph.tolist()))
        err, idx = match(Fs, found)
        row.update(cand_benar=kind.count("benar"), cand_duplikat=kind.count("duplikat"), cand_salah=kind.count("salah"),
                   reidentified=kind.count("benar"), precision=kind.count("benar") / len(kind),
                   lt_1pct=int(len(set(idx[err < 1e-2].tolist()))), lt_10pct=int(len(set(idx[err < 1e-1].tolist()))),
                   median_err=float(np.median(err)))
        np.savez_compressed(os.path.join(ck_dir, f"cands_acilmax_{tag}.npz"), found=Fh, nn1=nn2[:, 0], nn2=nn2[:, 1],
                            d1=d1, d2=d2, kind=np.array(kind), err_to_nearest_private=err, nearest_private=ph[idx],
                            phase=ph)
    print("acil_max", row, flush=True)
    json.dump(row, open(os.path.join(ck_dir, f"results_acilmax_{tag}.json"), "w"), indent=1)


def exp_acil_repeel():
    """Pengupasan dua tahap TANPA kumpulan kandidat:
    python3 run.py acil_repeel <src_root> <cfgkey> <tau> <tol2> [max_fail=300] [budget_s=38700] [rounds=4]
    Tahap 1 = kandidat SEMUA run acil_max di bawah src_root untuk cfgkey (mis. 1kelas_n200_g10; run ber-tol lain ikut
    bila embedding-nya identik bit per bit, jadi ΔA-nya sama). Penyerang menilai sendiri tiap
    kandidat lewat residu span φ(x̂) terhadap subruang sinyal AWAL V0 (tanpa kunci jawaban), lalu mendeflasi ulang HANYA
    kandidat dengan residu < tau (paling yakin dulu; skala dihitung ulang; kandidat yang arahnya sudah habis = duplikat,
    dilewati), kemudian mengupas sisanya dengan toleransi tol2. Diulang hingga `rounds` putaran atau tanpa kemajuan."""
    import glob as _glob
    from scipy.linalg import cho_factor, cho_solve
    import hashlib
    src, key, tau, tol2 = sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    maxf = int(sys.argv[6]) if len(sys.argv) > 6 else 300
    budget = float(sys.argv[7]) if len(sys.argv) > 7 else 38700
    rounds = int(sys.argv[8]) if len(sys.argv) > 8 else 4
    bps = sorted(q for q in _glob.glob(os.path.join(src, "**", f"base_acilmax_{key}*.npz"), recursive=True)
                 if os.path.basename(q)[len("base_acilmax_"):-4].split("_tol")[0] == key)
    assert bps, f"tidak ada base_acilmax_{key}*.npz di {src}"
    b = np.load(bps[0], allow_pickle=False)
    Femb, ph, Wfe, meta = b["Femb"], b["ph"], b["Wfe"], json.loads(str(b["meta"]))
    h0 = hashlib.sha256(Femb.tobytes() + ph.tobytes() + Wfe.tobytes()).hexdigest()
    pass1, sources = [], []
    for q in bps:
        bq = np.load(q, allow_pickle=False)
        if hashlib.sha256(bq["Femb"].tobytes() + bq["ph"].tobytes() + bq["Wfe"].tobytes()).hexdigest() != h0:
            print("dilewati (embedding beda):", q, flush=True); continue
        for cq in _glob.glob(os.path.join(os.path.dirname(q), "cands_acilmax_*.npz")):
            zq = np.load(cq, allow_pickle=False)
            pass1 += list(zq["found"]); sources.append(dict(file=os.path.basename(cq), candidates=int(len(zq["found"]))))
    print("kandidat tahap 1:", sources, flush=True)
    tag = f"{key}_tau{tau:g}_tol{tol2:g}"
    out_dir = os.environ.get("E9_CKPT_DIR", OUT)
    _, y, *_ = data()
    base = np.where(y < 5)[0]
    gamma, D = meta["gamma"], Wfe.shape[1]
    A0, dA = gram(Femb[base], Wfe, None), gram(Femb[ph], Wfe, None)
    I = np.eye(D)
    R0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2
    R1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2
    dA_hat = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
    V0, L0 = subspace_weyl(dA_hat)
    cand, t0, hist = list(pass1), time.time(), []
    found, st = [], None
    for rd in range(rounds):
        P = features(np.array(cand), Wfe, None)
        res = np.linalg.norm(P - (P @ V0) @ V0.T, axis=1) / np.linalg.norm(P, axis=1)
        V, L, seeds, skipped = V0.copy(), L0.copy(), [], 0
        Cn = np.array(cand) / np.linalg.norm(np.array(cand), axis=1, keepdims=True)
        used = []                                                          # arah x̂ yang sudah dideflasi
        for k in np.argsort(res):
            if not res[k] < tau:
                break
            if used and np.min(np.linalg.norm(Cn[used] - Cn[k], axis=1)) < 0.02:  # duplikat: arah x̂ hampir sama
                skipped += 1; continue
            phi = P[k]
            if not np.linalg.norm(phi - V @ (V.T @ phi)) / np.linalg.norm(phi) < tol2:   # arah sudah habis
                skipped += 1; continue
            beta = V.T @ phi; q = float(np.sum(beta ** 2 / L))
            if not q > 0:
                skipped += 1; continue
            s = 1.0 / np.sqrt(q); beta = s * beta
            l2, U2 = np.linalg.eigh(np.diag(L) - np.outer(beta, beta))
            kk = np.ones(len(l2), bool); kk[np.argmin(np.abs(l2))] = False
            V, L = V @ U2[:, kk], l2[kk]; seeds.append(s * cand[k]); used.append(k)
        st0 = dict(rank=V0.shape[1], lp_calls=0, via_lp=0, via_sla=0, rejected=0, rej_sla=0, rej_span=0, rej_cert=0,
                   sla_calls=0, sla_iters=[])
        rng = np.random.default_rng(2 + rd)
        left = budget - (time.time() - t0)
        if left <= 0:
            break
        state = dict(V=V, L=L, found=list(seeds), st=st0, fails=0, rng=rng.bit_generator.state, elapsed=0.0)
        found, st = peel_lcp(dA_hat, Wfe, None, rng=rng, rank="weyl", time_budget=left, max_fail=maxf, f_tol=max(1e-6, tol2),
                             span_tol=tol2, cert_tol=max(1e-8, tol2), verbose=True, state=state)
        new = len(found) - len(seeds)
        hist.append(dict(round=rd + 1, candidates_in=len(cand), seeded=len(seeds), skipped_dup=skipped, new=new,
                         remaining_rank=st["remaining_rank"], rej_sla=st["rej_sla"], rej_span=st["rej_span"],
                         time=time.time() - t0))
        print(f"putaran {rd + 1}: {len(seeds)} kandidat yakin dideflasi ulang ({skipped} dilewati), {new} kandidat baru, "
              f"sisa rank {st['remaining_rank']}, {time.time() - t0:.0f} s", flush=True)
        if new == 0:
            break
        cand = found
    n = len(ph); Fs = Femb[ph]
    row = dict(config=meta["config"], gamma=gamma, n=n, src_tol=meta["tol"], tau=tau, tol2=tol2, max_fail=maxf, budget=budget,
               rank_weyl=int(V0.shape[1]), pass1_sources=sources, pass1_candidates=int(len(pass1)), rounds=hist, verified=len(found),
               time=time.time() - t0, timed_out=bool(time.time() - t0 >= budget))
    if found:
        Fh = np.array(found)
        dd = (Fh ** 2).sum(1)[:, None] + (Femb ** 2).sum(1)[None] - 2 * Fh @ Femb.T
        nn2 = np.argsort(dd, axis=1)[:, :2]
        d1 = np.sqrt(np.maximum(dd[np.arange(len(Fh)), nn2[:, 0]], 0)); d2 = np.sqrt(np.maximum(dd[np.arange(len(Fh)), nn2[:, 1]], 0))
        kind = _account(nn2[:, 0], set(ph.tolist()))
        err, idx = match(Fs, found)
        ka, r5 = np.array(kind), d1 / d2 < 0.5
        row.update(cand_benar=kind.count("benar"), cand_duplikat=kind.count("duplikat"), cand_salah=kind.count("salah"),
                   precision=kind.count("benar") / len(kind), ratio_acc=int(r5.sum()), ratio_ok=int((ka[r5] == "benar").sum()),
                   ratio_wrong=int((ka[r5] == "salah").sum()),
                   lt_1pct=int(len(set(idx[err < 1e-2].tolist()))), lt_10pct=int(len(set(idx[err < 1e-1].tolist()))),
                   median_err=float(np.median(err)))
        np.savez_compressed(os.path.join(out_dir, f"cands_repeel_{tag}.npz"), found=Fh, nn1=nn2[:, 0], nn2=nn2[:, 1], d1=d1, d2=d2,
                            kind=ka, err_to_nearest_private=err, nearest_private=ph[idx], phase=ph)
    print("acil_repeel", row, flush=True)
    json.dump(row, open(os.path.join(out_dir, f"results_repeel_{tag}.json"), "w"), indent=1)


def exp_noise_long():
    """Verifikasi pertahanan noise TANPA batas waktu ketat:
    python3 run.py noise_long <sigma_rel> [budget_s] [max_fail] [tolcap].
    Konfigurasi & noise identik dgn noise2 (d=196, D=512, n=50, E dari rng 99). Menyimpan tiap kandidat.
    tolcap (bawaan 0.2) membatasi tol = min(tolcap, 10*eta); bila diberikan, nama berkas hasil diberi akhiran _tol<tolcap>."""
    sig = float(sys.argv[2])
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 3600
    maxf = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    tolcap = float(sys.argv[5]) if len(sys.argv) > 5 else 0.2
    tag = f"s{sig:g}" + (f"_tol{tolcap:g}" if len(sys.argv) > 5 else "")
    X, y, Xt, yt, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    rng = np.random.default_rng(11)
    pick = rng.choice(len(X), 50, replace=False)
    Xs = X[pick]
    Fs = features(Xs, G, c)
    C = Fs.T @ Fs
    s1 = float(np.median((Fs ** 2).sum(1)))
    E = np.random.default_rng(99).standard_normal((D, D)) * sig * s1
    E = (E + E.T) / np.sqrt(2)
    lam = np.linalg.eigvalsh(C + E)
    floor = max(-lam.min(), 1e-13 * lam.max())
    sigl = lam[lam > 3 * floor]
    eta = floor / sigl.min() if len(sigl) else 1.0
    tol = float(min(tolcap, max(1e-8, 10 * eta)))
    found, st = peel_lcp(C + E, G, c, rng=np.random.default_rng(1), rank="weyl", time_budget=budget, max_fail=maxf,
                         f_tol=max(1e-6, tol), span_tol=tol, cert_tol=max(1e-8, tol), verbose=True)
    np.savez_compressed(os.path.join(OUT, f"raw_noise_long_{tag}.npz"), found=np.array(found), private=pick,
                        stats=json.dumps(st, default=str))                      # simpan dulu sebelum evaluasi
    err, idx = match(Xs, found)
    row = dict(sigma_rel=sig, budget=budget, max_fail=maxf, tolcap=tolcap, rank_est=st["rank"], eta=float(eta), tol=tol,
               verified=len(found), time=st["time"], stop=_stop_reason(st, budget), remaining_rank=st["remaining_rank"],
               rej_sla=st["rej_sla"], rej_span=st["rej_span"], rej_cert=st["rej_cert"],
               n_err_lt_1e6=int(len(set(idx[err < 1e-6].tolist()))), n_err_lt_1e2=int(len(set(idx[err < 1e-2].tolist()))),
               n_err_lt_1e1=int(len(set(idx[err < 1e-1].tolist()))), wrong_gt_1e1=int((err >= 1e-1).sum()),
               median_err=float(np.median(err)) if len(err) else None)
    if found:
        # re-identifikasi di antara 60.000 citra latih (sama seperti ACIL): benar / duplikat / salah tunjuk
        Xh = np.array(found)
        dd = (Xh ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Xh @ X.T
        kind = _account(dd.argmin(1), set(pick.tolist()))
        row.update(cand_benar=kind.count("benar"), cand_duplikat=kind.count("duplikat"), cand_salah=kind.count("salah"))
        np.savez_compressed(os.path.join(OUT, f"cands_noise_long_{tag}.npz"), found=Xh, kind=np.array(kind),
                            err_to_nearest_private=err, nearest_private=pick[idx], private=pick)
    print("noise_long", row, flush=True); save(f"noise_long_{tag}", row)


if __name__ == "__main__":
    {"acil_max": exp_acil_max, "acil_repeel": exp_acil_repeel, "acil_long": exp_acil_long, "noise_long": exp_noise_long, "noise2_acc": exp_noise2_acc, "acil_embed3": exp_acil_embed3, "acil_embed2": exp_acil_embed2, "noise2": exp_noise2, "phase_sla": exp_phase_sla, "phase2": exp_phase2, "acil_embed": exp_acil_embed, "demo": exp_demo, "sweep": exp_sweep, "acil": exp_acil, "linear": exp_linear,
     "phase": exp_phase, "noise": exp_noise}[sys.argv[1]]()
