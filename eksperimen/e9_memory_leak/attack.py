"""E9 — Serangan rekonstruksi eksak terhadap memori autokorelasi (analytic learning).

Model korban: fitur acak φ(x) = ReLU(G^T x + c) (G: d×D, c: D; publik, bagian dari model),
memori/kiriman: C = Σ_i φ(x_i) φ(x_i)^T  (+ γI yang diketahui).

Serangan (aljabar murni):
 1. Eigen-dekomposisi C → basis ortonormal V (D×m) dari span{φ(x_i)} dan nilai eigen Λ.
 2. Setiap φ_i ≥ 0 dengan banyak nol eksak (ReLU). Dalam koordinat α (φ = Vα), φ_i adalah
    extreme ray dari kerucut K = {α : Vα ≥ 0} dengan |Z_i| ≫ m kendala aktif.
    Cari vertex polytope {α : Vα ≥ 0, 1^T Vα = 1} dengan LP (objektif acak).
 3. Murnikan: α = vektor singular terkecil dari V_Z (null space), Z = koordinat nol.
 4. Skala dari sertifikat φ^T C^+ φ = 1 (hat-matrix diagonal = 1 bila Φ full row rank).
 5. Pulihkan x dengan SPL least squares pada neuron aktif P: G_P^T x = φ_P − c_P.
 6. Verifikasi φ(x̂) = φ̂, lalu kupas: C ← C − φ̂φ̂^T (dikerjakan di koordinat V, rank turun 1).
"""
import time
import numpy as np
from scipy.optimize import linprog


def features(X, G, c):
    return np.maximum(X @ G + (0.0 if c is None else c), 0.0)


def subspace(C, rtol=None, floor=1e-14):
    """Basis span(C). rtol=None → rank dari celah (gap) log-eigen terbesar (tahan galat numerik)."""
    lam, U = np.linalg.eigh((C + C.T) / 2)
    if rtol is not None:
        keep = lam > rtol * lam.max()
        return U[:, keep], lam[keep]
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    pos = lam > floor * lam[0]
    lg = np.log10(np.clip(lam[pos], 1e-300, None))
    if len(lg) < 2:
        m = int(pos.sum())
    else:
        gaps = lg[:-1] - lg[1:]
        m = int(np.argmax(gaps)) + 1
        if gaps.max() < 3:          # tidak ada celah jelas → anggap semua positif = sinyal
            m = int(pos.sum())
    return U[:, :m], lam[:m]


def subspace_weyl(C, k=3.0):
    """Rank dari batas Weyl: C_asli ⪰ 0 ⇒ λ_min(C+E) ≥ −‖E‖, jadi |λ_min(C+E)| ≈ lantai noise.
    Simpan eigenvalue > k·|λ_min|; bila tidak ada eigenvalue negatif berarti, pakai celah-log biasa."""
    lam, U = np.linalg.eigh((C + C.T) / 2)
    floor = k * max(-lam.min(), 1e-13 * lam.max())
    if -lam.min() <= 1e-12 * lam.max():
        return subspace(C)
    keep = lam > floor
    idx = np.argsort(-lam[keep])
    return U[:, keep][:, idx], lam[keep][idx]


def invert(phi, G, c, ztol=1e-9):
    """x dari φ = ReLU(G^T x + c) via least squares pada koordinat aktif."""
    P = phi > ztol * phi.max()
    rhs = phi[P] if c is None else phi[P] - c[P]
    x, *_ = np.linalg.lstsq(G[:, P].T, rhs, rcond=None)
    phi_x = features(x[None], G, c)[0]
    return x, float(np.linalg.norm(phi_x - phi) / np.linalg.norm(phi)), int(P.sum())


def lp_vertex(V, rng, kind="gauss"):
    m = V.shape[1]
    if kind == "gauss":
        obj = rng.standard_normal(m)
    else:  # bobot positif acak pada koordinat fitur
        obj = V.T @ rng.exponential(size=V.shape[0])
    res = linprog(obj, A_ub=-V, b_ub=np.zeros(V.shape[0]), A_eq=V.sum(0)[None, :], b_eq=[1.0],
                  bounds=[(None, None)] * m, method="highs-ds")
    return None if res.status != 0 else res.x


def refine(V, a, ztol=1e-7, iters=3):
    """Null-space refinement: ulangi Z = koordinat ~0, a = vektor singular terkecil V_Z."""
    t = V @ a
    for _ in range(iters):
        Z = t <= ztol * np.abs(t).max()
        if Z.sum() < V.shape[1] - 1:
            return None, 0, np.inf
        _, s, Wt = np.linalg.svd(V[Z], full_matrices=False)
        a = Wt[-1]
        t = V @ a
        if t.sum() < 0:
            a, t = -a, -t
    Z = t <= ztol * np.abs(t).max()
    neg = float(-t.min() / t.max()) if t.min() < 0 else 0.0
    return a, int(Z.sum()), neg


def peel_attack(C, G, c, rng=None, max_fail=200, time_budget=600, rtol=1e-9, verbose=False,
                lp_kind="gauss", deg_margin=None):
    """Kembalikan list x̂ yang lolos verifikasi + statistik."""
    rng = rng or np.random.default_rng(0)
    t0 = time.time()
    V, L = subspace(C, rtol)
    m0 = V.shape[1]
    found, stats = [], dict(rank=m0, lp_calls=0, rejected_spurious=0, rejected_verify=0)
    fails = 0
    while V.shape[1] > 0 and fails < max_fail and time.time() - t0 < time_budget:
        m = V.shape[1]
        if m == 1:   # sisa satu: langsung
            a = np.array([1.0])
        else:
            a = lp_vertex(V, rng, lp_kind); stats["lp_calls"] += 1
            if a is None:
                fails += 1; continue
            a, nz, neg = refine(V, a)
            margin = deg_margin if deg_margin is not None else max(10, m // 10)
            if a is None or nz < m - 1 + margin or neg > 1e-8:
                stats["rejected_spurious"] += 1; fails += 1; continue
        # skala dari sertifikat: φ = s Va,  s^2 a^T Λ^{-1} a = 1
        s = 1.0 / np.sqrt(np.sum(a ** 2 / L))
        phi = s * (V @ a)
        if phi.sum() < 0:
            phi = -phi
        x, res, nP = invert(phi, G, c)
        beta = V.T @ phi
        Mnew = np.diag(L) - np.outer(beta, beta)
        l2, U2 = np.linalg.eigh(Mnew)
        if res > 1e-6 or l2.min() < -1e-8 * L.max():
            stats["rejected_verify"] += 1; fails += 1; continue
        found.append(x)
        keep = np.ones(len(l2), bool); keep[np.argmin(np.abs(l2))] = False
        V, L = V @ U2[:, keep], l2[keep]
        fails = 0
        if verbose and len(found) % 10 == 0:
            print(f"   found {len(found)}/{m0}  ({time.time()-t0:.1f}s, LP {stats['lp_calls']})", flush=True)
    stats["time"] = time.time() - t0
    stats["remaining_rank"] = int(V.shape[1])
    return found, stats


def pals_hom(P, V, G, L, iters=40):
    """PALS untuk ReLU tanpa bias (homogen): x = vektor eigen terkecil B^T B, skala dari sertifikat."""
    for it in range(iters):
        GP, VP = G[:, P], V[P]
        W = VP.T @ GP.T
        BtB = GP @ GP.T - W.T @ W
        ev, U = np.linalg.eigh(BtB)
        x = U[:, 0]
        u = x @ G
        if u[P].sum() < 0:                       # tanda: u harus positif pada pola aktif P yang diuji
            x, u = -x, -u
        Pn = u > 0
        if (Pn == P).all():
            break
        P = Pn
    phi = np.maximum(u, 0)
    a = V.T @ phi
    s = 1.0 / np.sqrt(np.sum(a ** 2 / L))       # φ^T C^+ φ = 1
    x, phi = s * x, s * phi
    resid = float(np.linalg.norm(phi - V @ (V.T @ phi)) / max(np.linalg.norm(phi), 1e-300))
    return x, phi, resid, it + 1


def pals(P, V, G, c, iters=40):
    """Pattern-Alternating Least Squares: cari x dengan ReLU(G^T x + c) ∈ span(V).
    Tebak pola aktif P → SPL min ||(I-VV^T)(Ĝ_P x + ĉ_P)|| (persamaan normal d×d) → perbarui P."""
    d = G.shape[0]
    for it in range(iters):
        GP, VP, cP = G[:, P], V[P], c[P]
        W = VP.T @ GP.T                                   # m×d
        BtB = GP @ GP.T - W.T @ W
        rhs = -(GP @ cP - W.T @ (VP.T @ cP))
        x = np.linalg.solve(BtB + 1e-12 * np.trace(BtB) / d * np.eye(d), rhs)
        u = x @ G + c
        Pn = u > 0
        if (Pn == P).all():
            break
        P = Pn
    phi = np.maximum(u, 0)
    resid = float(np.linalg.norm(phi - V @ (V.T @ phi)) / max(np.linalg.norm(phi), 1e-300))
    return x, phi, resid, it + 1


def sla(Z, V, G, c, iters=60, method="highs-ds", slack=0.0):
    """Mangasarian SLA untuk LCP campuran ReLU (ReLU sebagai komplementaritas):
         w = Vα ≥ 0,   s = w − (Gᵀx + c) ≥ 0,   wᵀs = 0   ⇔   φ(x) = Vα ∈ span(V).
    Minimasi fungsi cekung Σ_j min(w_j, s_j) dengan linearisasi berurutan; tiap iterasi = 1 LP di (α, x).
    Z: tebakan himpunan nol (w_j = 0). Tanpa bias (c=None): tambahkan normalisasi 1ᵀw = 1."""
    D, n = V.shape
    d = G.shape[0]
    cc = np.zeros(D) if c is None else c
    Aub = np.vstack([np.hstack([-V, np.zeros((D, d))]), np.hstack([-V, G.T])])
    bub = np.concatenate([np.zeros(D), -cc]) + slack          # relaksasi w ≥ −τ, s ≥ −τ (memori bernoise)
    Aeq = beq = None
    if c is None:
        Aeq = np.concatenate([V.sum(0), np.zeros(d)])[None]; beq = [1.0]
    prev = np.inf
    x = w = None
    for it in range(iters):
        obj = np.concatenate([V.sum(0), -G[:, ~Z].sum(1)])
        r = linprog(obj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(None, None)] * (n + d), method=method)
        if r.status != 0:
            return None, None, np.inf, it + 1
        a, x = r.x[:n], r.x[n:]
        w = V @ a
        s_ = w - (x @ G + cc)
        f = float(np.minimum(w, s_).clip(0).sum() / max(w.sum(), 1e-300))
        Zn = w <= s_
        if f < 1e-9 or ((Zn == Z).all() and f >= prev - 1e-12):
            break
        Z, prev = Zn, f
    return x, w, f, it + 1


def peel_hybrid(C, G, c, rng=None, max_fail=40, time_budget=1200, rtol=None, verbose=False,
                span_tol=1e-8, cert_tol=1e-8):
    """LP-vertex (+ refine null-space); jika vertex palsu → PALS dari pola vertex. Kupas rank-1."""
    rng = rng or np.random.default_rng(0)
    t0 = time.time()
    V, L = subspace(C, rtol)
    m0 = V.shape[1]
    found = []
    st = dict(rank=m0, lp_calls=0, via_lp=0, via_pals=0, rejected=0, pals_iters=[])
    fails = 0
    while V.shape[1] > 0 and fails < max_fail and time.time() - t0 < time_budget:
        m = V.shape[1]
        x = None
        if m == 1:
            a = np.array([1.0]); direct = True
        else:
            a0 = lp_vertex(V, rng); st["lp_calls"] += 1
            if a0 is None:
                fails += 1; continue
            a, nz, neg = refine(V, a0)
            direct = a is not None and nz >= m - 1 + max(10, m // 10) and neg < 1e-8
        if direct:
            s = 1.0 / np.sqrt(np.sum(a ** 2 / L))
            phi = s * (V @ a)
            if phi.sum() < 0:
                phi = -phi
            x, res, _ = invert(phi, G, c)
            phi = features(x[None], G, c)[0]
            ok = res < 1e-6
            how = "lp"
        else:
            t = V @ a0
            if c is None:
                x, phi, resid, it = pals_hom(t > 0, V, G, L)
            else:
                x, phi, resid, it = pals(t > 0, V, G, c)
            st["pals_iters"].append(it)
            ok = resid < span_tol
            how = "pals"
        if not ok:
            st["rejected"] += 1; fails += 1; continue
        beta = V.T @ phi
        l2, U2 = np.linalg.eigh(np.diag(L) - np.outer(beta, beta))
        if l2.min() < -cert_tol * L.max():               # sertifikat PSD gagal
            st["rejected"] += 1; fails += 1; continue
        keep = np.ones(len(l2), bool); keep[np.argmin(np.abs(l2))] = False
        V, L = V @ U2[:, keep], l2[keep]
        found.append(x); fails = 0
        st["via_" + how] += 1
        if verbose and len(found) % 25 == 0:
            print(f"   {len(found)}/{m0} ({time.time()-t0:.0f}s, lp {st['via_lp']}, pals {st['via_pals']})", flush=True)
    st["time"] = time.time() - t0
    st["remaining_rank"] = int(V.shape[1])
    st["pals_iters"] = float(np.mean(st["pals_iters"])) if st["pals_iters"] else None
    return found, st


def peel_lcp(C, G, c, rng=None, init=None, max_fail=30, time_budget=1800, rtol=None, verbose=False,
             span_tol=1e-8, cert_tol=1e-8, try_lp=True, f_tol=1e-6, rank="gap", state=None, checkpoint=None,
             ckpt_every=900.0):
    """Kupas sampel satu per satu.  Pencari: (1) vertex LP + null space (bila vertex 'asli');
    (2) SLA-komplementaritas dari pola awal init(rng) [default: pola vertex LP], lalu dipoles PALS.
    Setiap kandidat diverifikasi: φ(x̂) ∈ span(V) dan sertifikat PSD, lalu dideflasi rank-1."""
    rng = rng or np.random.default_rng(0)
    t0 = time.time()
    if state is not None:                                    # lanjutkan dari checkpoint (sesi baru)
        V, L, found, st, fails = state["V"], state["L"], list(state["found"]), dict(state["st"]), int(state["fails"])
        rng.bit_generator.state = state["rng"]
        m0, prev = st["rank"], float(state["elapsed"])
    else:
        V, L = subspace_weyl(C) if rank == "weyl" else subspace(C, rtol)
        m0, prev = V.shape[1], 0.0
        found = []
        st = dict(rank=m0, lp_calls=0, via_lp=0, via_sla=0, rejected=0, rej_sla=0, rej_span=0, rej_cert=0,
                  sla_calls=0, sla_iters=[])
        fails = 0
    t_ck = time.time()

    def snap():
        return dict(V=V, L=L, found=list(found), st=dict(st), fails=fails, rng=rng.bit_generator.state,
                    elapsed=prev + time.time() - t0)

    while V.shape[1] > 0 and fails < max_fail and time.time() - t0 < time_budget:
        if checkpoint is not None and time.time() - t_ck > ckpt_every:
            checkpoint(snap()); t_ck = time.time()
        m = V.shape[1]
        direct, a0 = False, None
        if m == 1:
            a, direct = np.array([1.0]), True
        elif try_lp:
            a0 = lp_vertex(V, rng); st["lp_calls"] += 1
            if a0 is not None:
                a, nz, neg = refine(V, a0)
                direct = a is not None and nz >= m - 1 + max(10, m // 10) and neg < 1e-8
        if direct:                                           # vertex 'asli': pola dari vertex (ambang adaptif)
            phi0 = V @ a
            if phi0.sum() < 0:
                phi0 = -phi0
            P1 = phi0 > max(1e-9, f_tol) * phi0.max()
            how = "lp"
        else:
            P0 = init(rng) if init is not None else ((V @ a0) > 0 if a0 is not None else rng.random(V.shape[0]) < 0.5)
            st["sla_calls"] += 1
            tau = 0.0
            if span_tol > 1e-8:                              # τ ≈ 3·tol·(entri tipikal φ); tipikal ‖φ‖² ≈ ΣL/m
                tau = 3 * span_tol * (np.sqrt(2.0) / V.shape[0] if c is None else np.sqrt(L.sum() / m / V.shape[0]))
            xs, w, f, it = sla(~P0, V, G, c, slack=tau)
            st["sla_iters"].append(it)
            if xs is None or f > f_tol:
                st["rejected"] += 1; st["rej_sla"] += 1; fails += 1; continue
            P1 = (xs @ G + (0.0 if c is None else c)) > 0     # pola dari x SLA (w_j>s_j ⇔ u_j>0)
            how = "sla"
        if c is None:                                        # poles: least squares pada pola (presisi penuh)
            x, phi, resid, _ = pals_hom(P1, V, G, L, iters=5)
        else:
            x, phi, resid, _ = pals(P1, V, G, c, iters=5)
        if not resid < span_tol:
            st["rejected"] += 1; st["rej_span"] += 1; fails += 1; continue
        beta = V.T @ phi
        l2, U2 = np.linalg.eigh(np.diag(L) - np.outer(beta, beta))
        if l2.min() < -cert_tol * L.max():
            st["rejected"] += 1; st["rej_cert"] += 1; fails += 1; continue
        keep = np.ones(len(l2), bool); keep[np.argmin(np.abs(l2))] = False
        V, L = V @ U2[:, keep], l2[keep]
        found.append(x); fails = 0
        st["via_" + how] += 1
        if verbose and len(found) % 25 == 0:
            print(f"   {len(found)}/{m0} ({time.time()-t0:.0f}s, lp {st['via_lp']}, sla {st['via_sla']})", flush=True)
    if checkpoint is not None:
        checkpoint(snap())
    st = dict(st)
    st["time"] = prev + time.time() - t0
    st["session_time"] = time.time() - t0
    st["remaining_rank"] = int(V.shape[1])
    st["fails_at_end"] = fails
    st["sla_iters"] = float(np.mean(st["sla_iters"])) if st["sla_iters"] else None
    return found, st


def match(Xtrue, Xhat):
    """Cocokkan tiap x̂ ke sampel asli terdekat; kembalikan galat relatif & indeks."""
    if len(Xhat) == 0:
        return np.array([]), np.array([], int)
    Xh = np.array(Xhat)
    d = ((Xh ** 2).sum(1)[:, None] + (Xtrue ** 2).sum(1)[None] - 2 * Xh @ Xtrue.T)
    idx = d.argmin(1)
    err = np.linalg.norm(Xh - Xtrue[idx], axis=1) / np.linalg.norm(Xtrue[idx], axis=1)
    return err, idx
