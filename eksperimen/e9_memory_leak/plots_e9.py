"""Grafik E9 (dibuat dari results_*.json / *.npz yang tersedia)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "figures")
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight", "legend.frameon": False})
NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


def J(name):
    p = os.path.join(HERE, f"results_{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def demo():
    p = os.path.join(HERE, "demo_images.npz")
    if not os.path.exists(p): return
    z = np.load(p)
    orig, rec, mi, lab = z["original"], z["recovered"], z["matched_idx"], z["labels"]
    pick = [k * 10 for k in range(10)]                       # satu citra per kelas
    fig, axs = plt.subplots(3, 10, figsize=(7.0, 2.45))
    for j, i in enumerate(pick):
        r = np.where(mi == i)[0][0]
        axs[0, j].imshow(orig[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axs[1, j].imshow(rec[r].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        im = axs[2, j].imshow(np.abs(rec[r] - orig[i]).reshape(28, 28) * 1e12, cmap="magma", vmin=0, vmax=2)
        axs[0, j].set_title(NAMES[lab[i]], fontsize=7)
    for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
    for a, t in zip(axs[:, 0], ["Asli\n(privat)", "Rekonstruksi\ndari ΦᵀΦ", "|selisih|"]):
        a.set_ylabel(t, fontsize=7.5)
    cb = fig.colorbar(im, ax=axs[2, :], orientation="horizontal", fraction=0.08, pad=0.12, aspect=50)
    cb.set_label("selisih piksel absolut  (×10⁻¹², piksel berskala 0–1)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(os.path.join(FIG, "e9_demo_reconstruction.png")); plt.close(fig)


def linear():
    p = os.path.join(HERE, "linear_ghosts.npz")
    r = J("linear")
    if not os.path.exists(p) or not r: return
    z = np.load(p)
    fig, axs = plt.subplots(2, 8, figsize=(6.2, 1.75))
    for j in range(8):
        axs[0, j].imshow(z["original"][j].reshape(28, 28), cmap="gray")
        axs[1, j].imshow(z["ghost"][j].reshape(28, 28), cmap="gray")
    for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel("X (asli)", fontsize=7.5); axs[1, 0].set_ylabel("OX (hantu)", fontsize=7.5)
    fig.suptitle(f"Fitur linear: C(X) dan C(OX) berbeda relatif {r['linear_rel_diff']:.1e} (identik);  "
                 f"fitur ReLU: {r['relu_rel_diff']:.2f}", fontsize=7.5, y=1.02)
    fig.savefig(os.path.join(FIG, "e9_linear_ghosts.png")); plt.close(fig)


def phase():
    old = J("phase")
    if not old: return
    def merged(*names):
        m = {}
        for nm in names:
            for r in (J(nm) or []):
                m[r["n"]] = r
        return [m[k] for k in sorted(m)]
    sla = merged("phase_sla", "phase_sla_hi")
    n_old = np.array([r["n"] for r in old])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    a1.plot(n_old, [r["sigma_min_oracle"] for r in old], color=C[2], marker=MK[0], ms=4)
    a1.axvline(316, color="#666666", ls="--", lw=1)
    a1.text(320, 0.085, "n* = D − d = 316", fontsize=7, color="#666666")
    a1.set_xlabel("n (d = 196, D = 512)"); a1.set_ylabel("σ_min [Ĝ_P | V]  (orakel)")
    a1.set_title("(a) identifiabilitas: SPL unik ⇔ σ_min > 0", fontsize=8)
    a2.plot(n_old, [100 * r["recovered"] / r["n"] for r in old], color=C[1], marker=MK[1], ms=4,
            label="LP+PALS (kupas penuh)")
    pub = merged("phase_sla_public", "phase_sla_public_hi")
    if sla:
        ns = np.array([r["n"] for r in sla])
        a2.plot(ns, [100 * r["true"] / r["K"] for r in sla], color=C[0], marker=MK[0], ms=4,
                label="SLA, tanpa prior")
    if pub:
        npub = np.array([r["n"] for r in pub])
        a2.plot(npub, [100 * r["true"] / r["K"] for r in pub], color=C[2], marker=MK[2], ms=4,
                label="SLA, awal citra publik")
    for nm, col, lab in [("phase2_vertex", C[0], "SLA kupas penuh, tanpa prior"),
                         ("phase2_public", C[2], "SLA kupas penuh, awal publik")]:
        for r in (J(nm) or []):
            a2.plot([r["n"]], [100 * r["recovered"] / r["n"]], marker="*", ms=11, color=col, ls="none",
                    markeredgecolor="white", markeredgewidth=0.8, label=lab, zorder=5)
    allw = [(r["n"], 100 * r["wrong"] / r["K"]) for r in sla + pub]
    if allw and max(w for _, w in allw) > 0:
        allw.sort()
        a2.plot([a for a, _ in allw], [b for _, b in allw], color=C[7], marker=MK[3], ms=4, ls=":",
                label="lolos uji tapi salah")
    a2.axvline(316, color="#666666", ls="--", lw=1)
    a2.set_xlabel("n (d = 196, D = 512)"); a2.set_ylabel("sampel asli ditemukan (%)"); a2.set_ylim(-3, 105)
    a2.set_title("(b) algoritma", fontsize=8)
    h, l = a2.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, handlelength=1.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, "e9_phase_transition.png")); plt.close(fig)


def noise():
    rows = J("noise2")
    if not rows: return
    s = np.array([max(r["sigma_rel"], 1e-12) for r in rows])
    n = 50
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    acc = J("noise2_acc")
    if acc:
        am = {r["sigma_rel"]: r for r in acc}
        sa = np.array([max(r["sigma_rel"], 1e-12) for r in acc])
        ax.semilogx(sa, [r["acc_test_tuned"] * 100 for r in acc], color=C[0], marker=MK[0], ms=4,
                    label="akurasi model, γ dipilih pembela (%)")
        ax.semilogx(sa, [r["acc_test_fixed"] * 100 for r in acc], color=C[0], lw=0.8, ls=":",
                    label="akurasi model, γ = 10 tetap (%)")
    else:
        ax.semilogx(s, [r["acc"] * 100 for r in rows], color=C[0], marker=MK[0], ms=4, label="akurasi model (%)")
    ax.semilogx(s, [r["n_err_lt_1e6"] / n * 100 for r in rows], color=C[1], marker=MK[1], ms=4, label="bocor eksak < 10⁻⁶, batas 400 s (%)")
    ax.semilogx(s, [r["n_err_lt_1e2"] / n * 100 for r in rows], color=C[7], marker=MK[2], ms=4, label="bocor < 1%, batas 400 s (%)")
    ax.semilogx(s, [r["n_err_lt_1e1"] / n * 100 for r in rows], color=C[6], marker=MK[3], ms=4, label="bocor < 10%, batas 400 s (%)")
    import glob
    lr = sorted((json.load(open(q)) for q in glob.glob(os.path.join(HERE, "kaggle_out", "noise*", "results_noise_long_s*.json"))),
                key=lambda r: r["sigma_rel"])
    if lr:                                                  # verifikasi tanpa batas waktu ketat (Kaggle)
        sl = [r["sigma_rel"] for r in lr]
        ax.semilogx(sl, [r["n_err_lt_1e2"] / n * 100 for r in lr], ls="none", marker="*", ms=10, color=C[7],
                    markeredgecolor="white", markeredgewidth=0.6, label="bocor < 1%, tanpa batas ketat (%)", zorder=5)
        ax.semilogx(sl, [r["n_err_lt_1e1"] / n * 100 for r in lr], ls="none", marker="*", ms=7, color=C[6],
                    markeredgecolor="white", markeredgewidth=0.5, label="bocor < 10%, tanpa batas ketat (%)", zorder=6)
        short = {r["sigma_rel"]: r["n_err_lt_1e2"] / n * 100 for r in rows}
        for r in lr:                                        # panah: angka berbatas waktu → angka bila waktunya cukup
            a, b = short.get(r["sigma_rel"]), r["n_err_lt_1e2"] / n * 100
            if a is not None and b - a > 5:
                ax.annotate("", xy=(r["sigma_rel"], b - 4), xytext=(r["sigma_rel"], a + 4),
                            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8, ls=":"))
                ax.text(r["sigma_rel"] * 2.2, b - 3, f"{r['n_err_lt_1e2']}/{n} bila\nwaktu cukup", fontsize=6.5,
                        color="#444444", va="top")
    # Analyze Gauss (Dwork dkk. 2014): σ = Δ·sqrt(2 ln(1.25/δ))/ε, Δ = max‖φ‖²; ε=1, δ=1e-5 → σ ≈ 4.84Δ
    r0 = [r for r in rows if r["sigma_rel"] > 0][0]
    s_dp = 4.84 * r0["sigma_rel"] / r0["sigma_over_maxnorm"]      # dalam satuan median‖φ‖²
    ax.axvline(s_dp, color="#666666", ls="--", lw=1)
    ax.text(s_dp * 0.8, 52, "DP\nε=1", fontsize=6.5, color="#555555", ha="right")
    ax.set_xlabel("σ noise / ‖φ‖² tipikal   (σ = 0 diplot di 10⁻¹²)"); ax.set_ylabel("Persentase"); ax.set_ylim(-3, 105)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.savefig(os.path.join(FIG, "e9_noise_defense.png")); plt.close(fig)


def member_acil():
    """Uji ruang nol pada ACIL: residu φ(f) semua 60.000 embedding data latih, anggota fase vs bukan anggota."""
    res = {r["run"]: r for r in (J("memtest_acil") or [])}
    runs = [k for k in ("1kelas-g10", "1kelas-g01") if os.path.exists(os.path.join(HERE, f"scores_memtest_acil_{k}.npz"))]
    if not runs: return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 2.5), sharey=True, squeeze=False)
    bins = np.logspace(-6.5, 0, 66)
    for ax, k in zip(axes[0], runs):
        z = np.load(os.path.join(HERE, f"scores_memtest_acil_{k}.npz"), allow_pickle=False)
        s, m = z["resid"].astype(float), z["member"]
        ax.hist(s[~m], bins=bins, histtype="stepfilled", color=C[0], alpha=0.55, lw=0,
                label=f"bukan anggota ({(~m).sum():,})".replace(",", "."))
        ax.hist(s[m], bins=bins, histtype="stepfilled", color=C[1], alpha=0.9, lw=0, label=f"anggota fase ({m.sum()})")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.7, 3e4)
        r = res.get(k)
        if r:
            b = r["member"]
            ax.set_title(f"γ = {r['gamma']:g} (rank Weyl {b['rank']}): {b['members_in_top_k']}/{r['n']} anggota\n"
                         f"di {r['n']} peringkat teratas", fontsize=8)
            if b["member_max"] < b["nonmember_min"]:
                y0 = 2e3
                ax.annotate("", xy=(b["nonmember_min"], y0), xytext=(b["member_max"], y0),
                            arrowprops=dict(arrowstyle="<->", color="#444444", lw=0.8))
                ax.text(np.sqrt(b["member_max"] * b["nonmember_min"]), y0 * 1.6,
                        f"celah {b['nonmember_min'] / b['member_max']:.0f}×", ha="center", fontsize=7, color="#333333")
        ax.set_xlabel("residu ruang nol ‖(I − V₀V₀ᵀ)φ‖ / ‖φ‖")
    axes[0][0].set_ylabel("jumlah citra (skala log)")
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.savefig(os.path.join(FIG, "e9_acil_membership.png")); plt.close(fig)


def noise_member():
    """Pertahanan noise vs uji keanggotaan (kumpulan 60.000 citra) dibanding serangan rekonstruksi."""
    rows = J("memtest_noise")
    if not rows: return
    s = np.array([max(r["sigma_rel"], 1e-12) for r in rows])
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    acc = J("noise2_acc")
    if acc:
        ax.semilogx([max(r["sigma_rel"], 1e-12) for r in acc], [r["acc_test_tuned"] * 100 for r in acc], color=C[0],
                    marker=MK[0], ms=3.5, lw=1, label="akurasi model, γ dipilih pembela (%)")
    ax.semilogx(s, [r["known_n"]["members_in_top_k"] / r["n"] * 100 for r in rows], color=C[2], marker=MK[1], ms=4,
                label="keanggotaan: anggota di 50 teratas, n diketahui (%)")
    ax.semilogx(s, [r["weyl"]["members_in_top_k"] / r["n"] * 100 for r in rows], color=C[3], marker=MK[2], ms=4,
                label="keanggotaan: anggota di 50 teratas, rank Weyl (%)")
    ax.semilogx(s, [r["known_n"]["auc"] * 100 for r in rows], color=C[4], marker=MK[3], ms=3.5, ls="--",
                label="keanggotaan: AUC, n diketahui (%)")
    ax.axhline(50, color="#999999", lw=0.7, ls=":")
    ax.text(2e-12, 51.5, "AUC acak = 50", fontsize=6.5, color="#777777")
    import glob
    lr = sorted((json.load(open(q)) for q in glob.glob(os.path.join(HERE, "kaggle_out", "noise*", "results_noise_long_s*.json"))),
                key=lambda r: r["sigma_rel"])
    if lr:
        ax.semilogx([r["sigma_rel"] for r in lr], [r["n_err_lt_1e2"] / 50 * 100 for r in lr], ls="none", marker="*", ms=9,
                    color=C[7], markeredgecolor="white", markeredgewidth=0.6, zorder=5,
                    label="rekonstruksi bocor < 1%, tanpa batas ketat (%)")
    r0 = [r for r in (J("noise2") or []) if r["sigma_rel"] > 0]
    if r0:
        s_dp = 4.84 * r0[0]["sigma_rel"] / r0[0]["sigma_over_maxnorm"]
        ax.axvline(s_dp, color="#666666", ls="--", lw=1)
        ax.text(s_dp * 0.8, 8, "DP\nε=1", fontsize=6.5, color="#555555", ha="right")
    ax.set_xlabel("σ noise / ‖φ‖² tipikal   (σ = 0 diplot di 10⁻¹²)"); ax.set_ylabel("Persentase"); ax.set_ylim(-3, 105)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    fig.savefig(os.path.join(FIG, "e9_noise_membership.png")); plt.close(fig)


if __name__ == "__main__":
    for f in (demo, linear, phase, noise, member_acil, noise_member):
        f()
    print(sorted(x for x in os.listdir(FIG) if x.startswith("e9")))
