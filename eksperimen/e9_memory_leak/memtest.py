"""Uji keanggotaan lewat ruang nol + skor keyakinan tanpa kumpulan kandidat (E9).

Ancaman "re-identifikasi" mengasumsikan penyerang punya kumpulan kandidat (60.000 data latih). Dengan kumpulan itu
penyerang tidak perlu merekonstruksi: cukup cek apakah φ(kandidat) berada di ruang sinyal memori, yaitu
residu ‖(I − VVᵀ)φ‖/‖φ‖ ≈ 0 (setara: φ ⊥ ruang nol memori). Anggota → residu ≈ lantai noise; bukan anggota → besar.

  python3 -I memtest.py acil <run_dir> [...]   run_dir = kaggle_out/acilmax*/<kernel>/ (base_ + cands_ acil_max)
      → results_memtest_acil.json: (A) skor tanpa kumpulan: residu φ(x̂) tiap kandidat rekonstruksi terhadap subruang
        sinyal awal V0; (B) uji keanggotaan pada 60.000 embedding data latih.
      ΔA dihitung ulang di mesin ini dari embedding yang sama (pembulatan sedikit beda dari Kaggle, secara statistik setara).
  python3 -I memtest.py noise <sigma> [...]     konfigurasi identik dengan noise2/noise_long (d=196, D=512, n=50)
      → results_memtest_noise.json: uji keanggotaan pada memori klien C + E.
File unduhan dibaca sebagai data saja (np.load tanpa pickle)."""
import sys, os, glob, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from attack import features, subspace_weyl
from run import data, featmap


def auc(p, n):
    """P(skor anggota < skor bukan-anggota) + ½·P(seri); skor kecil = lebih yakin anggota/benar."""
    from scipy.stats import rankdata
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return None
    r = rankdata(np.concatenate([p, n]))
    return float(1 - (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def residual(F, V):
    return np.linalg.norm(F - (F @ V) @ V.T, axis=1) / np.maximum(np.linalg.norm(F, axis=1), 1e-300)


def membership(score, mem, k):
    order = np.argsort(score)
    top = order[:k]
    return dict(auc=auc(score[mem], score[~mem]), k=int(k), members_in_top_k=int(mem[top].sum()),
                prec_at_k=float(mem[top].mean()), member_max=float(score[mem].max()),
                member_med=float(np.median(score[mem])), nonmember_min=float(score[~mem].min()),
                nonmember_below_member_max=int((score[~mem] < score[mem].max()).sum()))


def acil(dirs):
    from scipy.linalg import cho_factor, cho_solve
    _, y, *_ = data()
    base = np.where(y < 5)[0]
    rows = []
    for d in dirs:
        t0 = time.time()
        b = np.load(glob.glob(os.path.join(d, "base_acilmax_*.npz"))[0], allow_pickle=False)
        z = np.load(glob.glob(os.path.join(d, "cands_acilmax_*.npz"))[0], allow_pickle=False)
        Femb, ph, Wfe, meta = b["Femb"], b["ph"], b["Wfe"], json.loads(str(b["meta"]))
        gamma, D = meta["gamma"], Wfe.shape[1]
        A0 = np.zeros((D, D))
        for i in range(0, len(base), 5000):
            F = features(Femb[base[i:i + 5000]], Wfe, None); A0 += F.T @ F
        Fs = features(Femb[ph], Wfe, None); dA = Fs.T @ Fs
        I = np.eye(D)
        R0 = np.linalg.inv(A0 + gamma * I); R0 = (R0 + R0.T) / 2
        R1 = np.linalg.inv(A0 + dA + gamma * I); R1 = (R1 + R1.T) / 2
        dA_hat = cho_solve(cho_factor(R1), cho_solve(cho_factor(R0), (R0 - R1).T).T); dA_hat = (dA_hat + dA_hat.T) / 2
        V0, L0 = subspace_weyl(dA_hat)
        # (A) kandidat rekonstruksi: residu span terhadap V0 (dihitung penyerang tanpa kumpulan kandidat)
        kind = z["kind"]; pos = kind == "benar"
        res = residual(features(z["found"], Wfe, None), V0)
        A = dict(auc=auc(res[pos], res[~pos]), resid_benar_med=float(np.median(res[pos])),
                 resid_tidak_med=float(np.median(res[~pos])) if (~pos).any() else None)
        for t in (1e-3, 3e-3, 1e-2):
            a = res < t
            A[f"lt_{t:g}"] = dict(diterima=int(a.sum()), benar=int(pos[a].sum()), salah=int((kind[a] == "salah").sum()),
                                 duplikat=int((kind[a] == "duplikat").sum()))
        # (B) uji keanggotaan pada 60.000 embedding data latih
        s = np.empty(len(Femb))
        for i in range(0, len(Femb), 5000):
            s[i:i + 5000] = residual(features(Femb[i:i + 5000], Wfe, None), V0)
        mem = np.zeros(len(Femb), bool); mem[ph] = True
        key = {Femb[i].tobytes() for i in ph}
        B = membership(s, mem, len(ph))
        B.update(rank=int(V0.shape[1]), prec_at_rank=float(mem[np.argsort(s)[:V0.shape[1]]].mean()),
                 duplikat_persis=int(sum(1 for j in np.where(~mem)[0] if Femb[j].tobytes() in key)))
        row = dict(run=os.path.basename(os.path.normpath(d)), config=meta["config"], gamma=gamma, tol=meta["tol"],
                   n=int(len(ph)), pool=int(len(Femb)), pool_free=A, member=B, time=time.time() - t0)
        rows.append(row)
        np.savez_compressed(os.path.join(HERE, f"scores_memtest_acil_{row['run']}.npz"), resid=s.astype(np.float32), member=mem,
                            label=y.astype(np.int8), cand_resid=res, cand_kind=kind)
        print(f"{row['run']}: (A) AUC {A['auc']:.3f} | (B) rank {B['rank']}, {B['members_in_top_k']}/{len(ph)} di top-{len(ph)}, "
              f"AUC {B['auc']:.5f}, anggota maks {B['member_max']:.1e}, bukan-anggota min {B['nonmember_min']:.1e}", flush=True)
    json.dump(rows, open(os.path.join(HERE, "results_memtest_acil.json"), "w"), indent=1)


def noise(sigmas):
    X, y, *_ = data(pool=True)
    d, D = 196, 512
    G, c = featmap(d, D, seed=5)
    pick = np.random.default_rng(11).choice(len(X), 50, replace=False)
    Fs = features(X[pick], G, c); C = Fs.T @ Fs
    s1 = float(np.median((Fs ** 2).sum(1)))
    Z = np.random.default_rng(99).standard_normal((D, D))
    mem = np.zeros(len(X), bool); mem[pick] = True
    rows = []
    for sig in sigmas:
        E = Z * sig * s1; E = (E + E.T) / np.sqrt(2)
        lam, U = np.linalg.eigh(C + E)
        floor = max(-lam.min(), 1e-13 * lam.max())
        Vw, Vn = U[:, lam > 3 * floor], U[:, -50:]
        rw, rn = np.empty(len(X)), np.empty(len(X))
        for i in range(0, len(X), 5000):
            F = features(X[i:i + 5000], G, c)
            rw[i:i + 5000], rn[i:i + 5000] = residual(F, Vw), residual(F, Vn)
        row = dict(sigma_rel=sig, rank_weyl=int(Vw.shape[1]), n=50, pool=int(len(X)),
                   weyl=membership(rw, mem, 50), known_n=membership(rn, mem, 50))
        rows.append(row)
        print(f"σ={sig:g}: rank {row['rank_weyl']} | rank Weyl: AUC {row['weyl']['auc']:.4f}, top-50 {row['weyl']['members_in_top_k']}/50 | "
              f"n diketahui: AUC {row['known_n']['auc']:.4f}, top-50 {row['known_n']['members_in_top_k']}/50", flush=True)
    json.dump(rows, open(os.path.join(HERE, "results_memtest_noise.json"), "w"), indent=1)


if __name__ == "__main__":
    {"acil": lambda a: acil(a), "noise": lambda a: noise([float(v) for v in a])}[sys.argv[1]](sys.argv[2:])
