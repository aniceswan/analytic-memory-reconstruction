"""English figures for the paper (single-column width), generated only from the result files.
Run: python3 paper_figs.py  ->  ../../paper/figs/*.png   (re-run whenever new Kaggle results arrive)."""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
KO = os.path.join(HERE, "kaggle_out")
EXT = os.path.join(HERE, "external")
CIFAR = os.path.expanduser("~/.local/share/algeo-audit/cifar/cifar-100-binary/train.bin")
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper", "figs")
os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "lines.linewidth": 1.4, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
W = 3.35                                     # one IEEE column (inches)
NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


def J(path):
    return json.load(open(path)) if os.path.exists(path) else None


def acil_runs():
    """All ACIL max runs, newest result per (config, gamma, tol)."""
    rows = {}
    for f in glob.glob(os.path.join(KO, "acilmax*", "*", "results_acilmax_*.json")):
        r = json.load(open(f))
        k = (r["config"], float(r["gamma"]), float(r["tol"]))
        if k not in rows or r.get("sessions", 1) >= rows[k].get("sessions", 1):
            rows[k] = r
    return rows


def fig_demo():
    z = np.load(os.path.join(HERE, "demo_images.npz"), allow_pickle=False)
    orig, rec, mi, lab = z["original"], z["recovered"], z["matched_idx"], z["labels"]
    cls = [0, 1, 3, 5, 7, 9]
    pick = [k * 10 for k in cls]
    fig, axs = plt.subplots(3, len(pick), figsize=(W, 1.95))
    for j, i in enumerate(pick):
        r = np.where(mi == i)[0][0]
        axs[0, j].imshow(orig[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axs[1, j].imshow(rec[r].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        im = axs[2, j].imshow(np.abs(rec[r] - orig[i]).reshape(28, 28) * 1e12, cmap="magma", vmin=0, vmax=2)
        axs[0, j].set_title(NAMES[lab[i]], fontsize=7, pad=2)
    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
    for a, t in zip(axs[:, 0], ["Private", "Recovered", "|Error|"]):
        a.set_ylabel(t, fontsize=7)
    cb = fig.colorbar(im, ax=axs[2, :], orientation="horizontal", fraction=0.10, pad=0.10, aspect=45)
    cb.set_label(r"Absolute pixel error ($\times10^{-12}$, pixels in [0, 1])", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5)
    cb.outline.set_linewidth(0.4)
    fig.savefig(os.path.join(OUT, "fig_demo.png")); plt.close(fig)


def fig_tolerance():
    rows = acil_runs()
    series = [("1kelas_n200", 10.0, "1 class, $\\gamma$ = 10"), ("5kelas_n200", 10.0, "5 classes, $\\gamma$ = 10"),
              ("1kelas_n200", 1.0, "1 class, $\\gamma$ = 1"), ("1kelas_n200", 0.1, "1 class, $\\gamma$ = 0.1")]
    fig, ax = plt.subplots(figsize=(W, 2.15))
    ax.axhline(200, color="#9a9a9a", lw=0.8, ls="--", zorder=0)
    ax.text(0.205, 203, "all 200 phase samples", fontsize=6.5, color="#666666", ha="left", va="bottom")
    for i, (cfg, g, lab) in enumerate(series):
        pts = sorted((t, r["cand_benar"]) for (c, gg, t), r in rows.items() if c == cfg and gg == g)
        if not pts: continue
        t, v = zip(*pts)
        ax.plot(t, v, color=C[i], marker=MK[i], ms=4, label=lab, markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xticks([0.2, 0.1, 0.05, 0.02]); ax.set_xticklabels(["0.2", "0.1", "0.05", "0.02"])
    ax.minorticks_off()
    ax.set_xlabel("Verification tolerance (tighter to the right)")
    ax.set_ylabel("Correctly re-identified samples")
    ax.set_ylim(0, 215)
    ax.legend(loc="lower right", ncol=2, columnspacing=1.0, handlelength=1.6)
    fig.savefig(os.path.join(OUT, "fig_tolerance.png")); plt.close(fig)


def fig_membership():
    res = {r["run"]: r for r in (J(os.path.join(HERE, "results_memtest_acil.json")) or [])}
    runs = [k for k in ("1kelas-g10", "1kelas-g01") if os.path.exists(os.path.join(HERE, f"scores_memtest_acil_{k}.npz"))]
    fig, axes = plt.subplots(len(runs), 1, figsize=(W, 1.45 * len(runs) + 0.35), sharex=True, squeeze=False)
    bins = np.logspace(-6.5, 0, 66)
    for ax, k, tag in zip(axes[:, 0], runs, "ab"):
        z = np.load(os.path.join(HERE, f"scores_memtest_acil_{k}.npz"), allow_pickle=False)
        s, m = z["resid"].astype(float), z["member"]
        ax.hist(s[~m], bins=bins, histtype="stepfilled", color=C[0], alpha=0.55, lw=0, label=f"Non-members ({(~m).sum():,})")
        ax.hist(s[m], bins=bins, histtype="stepfilled", color=C[1], alpha=0.95, lw=0, label=f"Phase members ({m.sum()})")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.7, 4e4)
        r = res.get(k)
        if r:
            b = r["member"]
            ax.set_title(f"({tag}) $\\gamma$ = {r['gamma']:g}: Weyl rank {b['rank']}, "
                         f"{b['members_in_top_k']}/{r['n']} members in the top {r['n']}", fontsize=7.5, pad=3)
            if b["member_max"] < b["nonmember_min"]:
                y0 = 2.5e3
                ax.annotate("", xy=(b["nonmember_min"], y0), xytext=(b["member_max"], y0),
                            arrowprops=dict(arrowstyle="<->", color="#444444", lw=0.7))
                ax.text(np.sqrt(b["member_max"] * b["nonmember_min"]), y0 * 1.7,
                        f"gap {b['nonmember_min'] / b['member_max']:.0f}$\\times$", ha="center", fontsize=6.5, color="#333333")
        ax.set_ylabel("Count (log)")
    axes[-1, 0].set_xlabel(r"Null-space residual $\|(I - V_0V_0^{\mathrm{T}})\varphi(f)\| \,/\, \|\varphi(f)\|$")
    axes[-1, 0].legend(loc="upper left", fontsize=6.5)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig_membership.png")); plt.close(fig)


def fig_noise():
    mem = J(os.path.join(HERE, "results_memtest_noise.json")) or []
    acc = J(os.path.join(HERE, "results_noise2_acc.json")) or []
    tight, loose = {}, {}
    for f in glob.glob(os.path.join(KO, "noise*", "**", "results_noise_long_s*.json"), recursive=True):
        r = json.load(open(f))
        n_ok = r.get("cand_benar", 0) or 0
        if r.get("tolcap", 0.2) <= 0.02 or r["tol"] <= 0.03:          # calibrated tolerance (<= 0.03)
            tight[r["sigma_rel"]] = n_ok
        if r.get("tolcap", 0.2) == 0.2 and r["tol"] > 0.03:
            loose[r["sigma_rel"]] = n_ok
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.5), sharex=True, gridspec_kw={"height_ratios": [1.45, 1]})
    m = sorted((r["sigma_rel"], r["rank_weyl"], r["weyl"]["members_in_top_k"]) for r in mem if r["sigma_rel"] > 0)
    s_m = [a for a, _, _ in m]
    a1.plot(s_m, [b for _, b, _ in m], color="#8a8a8a", lw=1.0, ls="--", label="Weyl rank estimate")
    a1.plot(s_m, [c for _, _, c in m], color=C[2], marker=MK[2], ms=3.5, label="Membership test (top 50)")
    if tight:
        k = sorted(tight); a1.plot(k, [tight[x] for x in k], color=C[0], marker=MK[0], ms=4,
                                    label="Reconstruction, tol. 0.02")
    if loose:
        k = sorted(loose); a1.plot(k, [loose[x] for x in k], color=C[1], marker=MK[1], ms=3.5, ls=":",
                                    label="Reconstruction, tol. 0.2 (old)")
    a1.set_ylabel("Count (out of n = 50)"); a1.set_ylim(-3, 56)
    a1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17), fontsize=6.3, handlelength=1.8)
    a1.set_title("(a) Leakage", fontsize=7.5, pad=3)
    s_a = [r["sigma_rel"] for r in acc if r["sigma_rel"] > 0]
    a2.plot(s_a, [100 * r["acc_test_tuned"] for r in acc if r["sigma_rel"] > 0], color=C[6], marker=MK[3], ms=3.5)
    a2.axvline(12.8, color="#9a9a9a", lw=0.8, ls="--")
    a2.text(9.5, 80.5, r"DP ($\varepsilon$=1)", fontsize=6.5, color="#555555", ha="right")
    a2.set_ylabel("Test accuracy (%)"); a2.set_ylim(72, 86)
    a2.set_title("(b) Utility", fontsize=7.5, pad=3)
    a2.set_xscale("log"); a2.set_xlabel(r"Noise level $\sigma$ (relative to median $\|\varphi\|^2$)")
    a2.set_xlim(5e-11, 30)
    fig.tight_layout(h_pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_noise.png")); plt.close(fig)


def fig_capacity():
    old = J(os.path.join(HERE, "results_phase.json"))
    if not old: return
    def merged(*names):
        mm = {}
        for nm in names:
            for r in (J(os.path.join(HERE, f"results_{nm}.json")) or []):
                mm[r["n"]] = r
        return [mm[k] for k in sorted(mm)]
    sla, pub = merged("phase_sla", "phase_sla_hi"), merged("phase_sla_public", "phase_sla_public_hi")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.3), sharex=True)
    n_old = [r["n"] for r in old]
    a1.plot(n_old, [r["sigma_min_oracle"] for r in old], color=C[2], marker=MK[0], ms=3.5)
    for a in (a1, a2):
        a.axvline(316, color="#9a9a9a", lw=0.8, ls="--")
    a1.text(322, 0.08, "$n^* = D - d = 316$", fontsize=6.8, color="#555555")
    a1.set_ylabel(r"$\sigma_{\min}$ of $[\hat G_P \;|\; V]$")
    a1.set_title("(a) Identifiability (unique solution iff $\\sigma_{\\min} > 0$)", fontsize=7.5, pad=3)
    if sla:
        a2.plot([r["n"] for r in sla], [100 * r["true"] / r["K"] for r in sla], color=C[0], marker=MK[0], ms=3.5,
                label="Single SLA trial, no prior")
    if pub:
        a2.plot([r["n"] for r in pub], [100 * r["true"] / r["K"] for r in pub], color=C[1], marker=MK[1], ms=3.5,
                label="Single SLA trial, public start")
    full = []
    for f in glob.glob(os.path.join(HERE, "results_phase2_*.json")) + glob.glob(os.path.join(KO, "phase2cap", "**", "results_phase2_*.json"), recursive=True):
        for r in (json.load(open(f)) or []):
            full.append((r["n"], 100 * r["recovered"] / r["n"], r.get("init", ""), r.get("remaining_rank", 0) > 0))
    done_lab = cut_lab = False
    for n, v, kind, cut in sorted(full):
        col = C[0] if kind == "vertex" else C[1]
        if cut:                                      # cut by the session time limit: a lower bound only
            a2.plot([n], [v], marker="*", ms=9, mfc="white", color=col, ls="none", markeredgewidth=0.9, zorder=5,
                    label=None if cut_lab else "Full peeling, cut at 10.5 h")
            cut_lab = True
        else:
            a2.plot([n], [v], marker="*", ms=9, color=col, ls="none", markeredgecolor="white", markeredgewidth=0.6,
                    zorder=5, label=None if done_lab else "Full peeling run")
            done_lab = True
    a2.set_ylabel("Private samples found (%)"); a2.set_ylim(-4, 106)
    a2.set_xlabel("Number of private samples $n$ ($d$ = 196, $D$ = 512)")
    a2.set_title("(b) Algorithm", fontsize=7.5, pad=3)
    a2.legend(loc="center right", fontsize=6.3)
    fig.tight_layout(h_pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_capacity.png")); plt.close(fig)


def fig_stsa():
    """External validation on STSA: recovered private CIFAR-100 photos, and why each match is certain."""
    summ = J(os.path.join(EXT, "stsa_summary.json"))
    if not summ or not os.path.exists(CIFAR):
        raise FileNotFoundError("stsa_summary.json or CIFAR-100 missing")
    imgs = np.fromfile(CIFAR, np.uint8).reshape(50000, 3074)[:, 2:].reshape(50000, 3, 32, 32).transpose(0, 2, 3, 1)

    def ids(case):
        return np.load(os.path.join(EXT, f"stsa_{case}.npz"), allow_pickle=False)["ids"]
    # three random apples (the class and count of STSA's own test), then a spread of the ten-class recovery
    apples = list(ids("apple3_s2"))
    ten = list(ids("ten100"))[:: max(1, len(ids("ten100")) // 6)][:5]
    pick = apples + ten

    fig = plt.figure(figsize=(W, 2.62))
    gs = fig.add_gridspec(2, len(pick), height_ratios=[0.62, 2.05], hspace=0.62, wspace=0.12,
                          top=0.9, bottom=0.11, left=0.145, right=0.985)
    for j, i in enumerate(pick):
        ax = fig.add_subplot(gs[0, j]); ax.imshow(imgs[i]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6); s.set_color("#c9a227" if j < 3 else "#b7bbc0")
    fig.text(0.5, 0.985, "Private CIFAR-100 photos re-identified from STSA client uploads", ha="center",
             va="top", fontsize=7.5)

    ax = fig.add_subplot(gs[1, :])
    order = sorted(summ.values(), key=lambda r: (r["n"], r["prec"]))
    seen = {"f32": False, "f64": False}
    for r in order:
        col = C[0] if r["prec"] == "f32" else C[1]
        lab = None
        if not seen[r["prec"]]:
            lab = ("float32 (a real client)" if r["prec"] == "f32" else "float64"); seen[r["prec"]] = True
        ax.plot([r["n"]], [r["max_err"]], "o" if r["prec"] == "f32" else "D", ms=5, color=col,
                markeredgecolor="white", markeredgewidth=0.5, label=lab, zorder=4)
        ax.plot([r["n"]], [r["margin_min"]], "_", ms=9, color="#8a8a8a", markeredgewidth=1.4,
                label="nearest other photo" if r is order[0] else None, zorder=3)
        ax.plot([r["n"], r["n"]], [r["max_err"], r["margin_min"]], color="#d7d9dc", lw=3, zorder=1)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_xticks([3, 20, 50, 100, 200, 500, 1000]); ax.set_xticklabels(["3", "20", "50", "100", "200", "500", "1000"]); ax.minorticks_off()
    ax.set_ylim(3e-16, 5)
    ax.set_xlabel("Private photos uploaded in the matrix $n$   ($d = 512$, $D = 5000$)")
    ax.set_ylabel("Relative distance")
    ax.set_title("Recovery error sits far below the gap to any other photo, so every match is certain",
                 fontsize=6.6, pad=4)
    ax.legend(loc="lower left", bbox_to_anchor=(0.09, 0.02), fontsize=6.0, handlelength=1.3,
              labelspacing=0.3, borderpad=0.3)
    fig.savefig(os.path.join(OUT, "fig_stsa.png")); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_demo, fig_tolerance, fig_membership, fig_noise, fig_capacity, fig_stsa):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:                       # one missing input must not stop the others
            print("SKIP", f.__name__, type(e).__name__, e)
