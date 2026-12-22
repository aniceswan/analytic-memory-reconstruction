"""Build every README picture in docs/assets/ from the saved experiment outputs.

    python3 docs/make_assets.py        (from the repository root)

Charts are drawn twice (light and dark GitHub theme, transparent background) from the result JSON files of the
runs reported in the paper; the GIF and the ghost picture show saved arrays. Nothing is simulated.
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E9 = os.path.join(ROOT, "eksperimen", "e9_memory_leak")
KO = os.path.join(E9, "kaggle_out")
AS = os.path.join(ROOT, "docs", "assets")
os.makedirs(AS, exist_ok=True)
J = lambda p: json.load(open(p, encoding="utf-8"))

# palette: validated default categorical slots 1-3 (light / dark steps), text inks, hairlines
TH = {"light": dict(ink="#1f2328", ink2="#59636e", grid="#e7e7e7", axis="#c2c2c2", s1="#257de0", s2="#f47230",
                    s3="#00b894", muted="#c9ced4", card="#f6f8fa", border="#d1d9e0", accent="#257de0"),
      "dark": dict(ink="#f0f6fc", ink2="#9198a1", grid="#262c36", axis="#3d444d", s1="#338ced", s2="#e76624",
                   s3="#00a888", muted="#3d444d", card="#151b23", border="#3d444d", accent="#338ced")}
SANS = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


# ================================================================ data
CFG = [(("1kelas_n200", 10.0), "One class, γ = 10"), (("5kelas_n200", 10.0), "Five classes, γ = 10"),
       (("1kelas_n200", 1.0), "One class, γ = 1"), (("1kelas_n200", 0.1), "One class, γ = 0.1")]
acil = {}
for f in glob.glob(os.path.join(KO, "acilmax*", "*", "results_acilmax_*.json")):
    r = J(f)
    if "_s2_" in f or "_s3_" in f or r["n"] != 200:
        continue
    acil.setdefault((r["config"], r["gamma"]), []).append(
        dict(tol=r["tol"], ok=r["cand_benar"], bad=r["verified"] - r["cand_benar"], left=r["remaining_rank"], weyl=r["rank_weyl"]))
known = {}
for f in glob.glob(os.path.join(KO, "acil_knownn", "**", "results_acil_knownn_*.json"), recursive=True):
    r = J(f)
    known.setdefault(r["gamma"], []).append(dict(tol=r["tol"], ok=r["cand_benar"], bad=r["verified"] - r["cand_benar"],
                                                 left=r["remaining_rank"], weyl=r["rank_weyl"]))

noise = {}
for f in glob.glob(os.path.join(KO, "noise3", "**", "results_noise_long_s*.json"), recursive=True):
    r = J(f); noise.setdefault(r["sigma_rel"], {})["recon"] = r.get("cand_benar") or 0
for r in J(os.path.join(E9, "results_memtest_noise.json")):
    noise.setdefault(r["sigma_rel"], {}).update(mw=r["weyl"]["members_in_top_k"], mk=r["known_n"]["members_in_top_k"])
for r in J(os.path.join(E9, "results_noise2_acc.json")):
    noise.setdefault(r["sigma_rel"], {})["acc"] = 100 * r["acc_test_tuned"]

cap = {r["n"]: r["sigma_min_oracle"] for r in J(os.path.join(E9, "results_phase.json"))}
def rates(*names):
    mm = {}
    for nm in names:
        for r in J(os.path.join(E9, f"results_{nm}.json")):
            mm[r["n"]] = 100 * r["true"] / r["K"]
    return mm
sla, pub = rates("phase_sla", "phase_sla_hi"), rates("phase_sla_public", "phase_sla_public_hi")


# ================================================================ chart helpers
def style(t):
    c = TH[t]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": c["ink"], "axes.labelcolor": c["ink2"],
                         "xtick.color": c["ink2"], "ytick.color": c["ink2"], "axes.edgecolor": c["axis"],
                         "axes.facecolor": "none", "figure.facecolor": "none", "savefig.facecolor": "none",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlelocation": "left"})
    return c


def header(fig, c, title, sub):
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=17, fontweight="bold", color=c["ink"])
    fig.text(0.012, 0.915, sub, ha="left", va="top", fontsize=11.5, color=c["ink2"])


def save(fig, name, t):
    fig.savefig(os.path.join(AS, f"{name}-{t}.png"), dpi=200, transparent=True)
    plt.close(fig)


def hgrid(ax, c):
    ax.yaxis.grid(True, color=c["grid"], lw=0.8); ax.set_axisbelow(True)


# ================================================================ 1. tolerance
def chart_tolerance(t):
    c = style(t)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.745, bottom=0.085, hspace=0.42, wspace=0.30)
    header(fig, c, "A tight tolerance turns 141 into 200",
           "ACIL phase of 200 images. Every direction of the span ends up as a correct sample, a wrong one, or unpeeled.")
    for ax, (key, name) in zip(axes.flat, CFG):
        rows = sorted(acil[key], key=lambda d: -d["tol"])
        labels = [f"τ ≤ {d['tol']:g}" for d in rows]
        if key[1] == 0.1:
            best = max(known[0.1], key=lambda d: d["ok"])
            rows = rows + [best]; labels.append(f"n known\nτ ≤ {best['tol']:g}")
        y = np.arange(len(rows))[::-1]
        for yi, d in zip(y, rows):
            x0 = 0
            for v, col in ((d["ok"], c["s1"]), (d["bad"], c["s2"]), (d["left"], c["muted"])):
                if v:
                    ax.barh(yi, v - 1.2, left=x0, height=0.62, color=col, lw=0); x0 += v
            ax.text(x0 + 4, yi, f"{d['ok']}", va="center", ha="left", fontsize=10.5, color=c["ink"],
                    fontweight="bold" if d["ok"] >= 197 else "normal")
        ax.set_yticks(y, labels, fontsize=9.5); ax.set_xlim(0, 228); ax.set_xticks([0, 50, 100, 150, 200])
        ax.spines["left"].set_visible(False); ax.xaxis.grid(True, color=c["grid"], lw=0.8); ax.set_axisbelow(True)
        ax.set_title(name, fontsize=11.5, fontweight="bold", color=c["ink"], pad=6)
    for ax in axes[1]:
        ax.set_xlabel("directions of the span", fontsize=10)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c[k]) for k in ("s1", "s2", "muted")]
    fig.legend(hs, ["correct sample", "wrong candidate", "left unpeeled"], loc="upper left", bbox_to_anchor=(0.005, 0.875),
               ncol=3, frameon=False, fontsize=10.5, handlelength=1.1, columnspacing=1.6)
    save(fig, "chart-tolerance", t)


# ================================================================ 2. gamma
def chart_gamma(t):
    c = style(t)
    G = [10.0, 1.0, 0.1, 0.01, 0.001]
    weyl_rank, weyl_att, kn = [], [], []
    for g in G:
        rows = acil.get(("1kelas_n200", g), [])
        kr = known.get(g, [])
        weyl_rank.append((rows or kr)[0]["weyl"])
        weyl_att.append(max(d["ok"] for d in rows) if rows else None)
        kn.append(max(d["ok"] for d in kr) if kr else max(d["ok"] for d in rows))
    x = np.arange(len(G))
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    fig.subplots_adjust(left=0.075, right=0.80, top=0.76, bottom=0.14)
    header(fig, c, "A smaller γ hides directions, not samples",
           "One-class ACIL phase of 200. Rounding makes the rank rule drop directions; knowing n = 200 brings them back.")
    hgrid(ax, c)
    ax.plot(x, weyl_rank, color=c["ink2"], lw=1.6, ls=(0, (4, 3)), marker="o", ms=6, mfc="none", mew=1.6)
    xa = [i for i, v in enumerate(weyl_att) if v is not None]
    ax.plot(xa, [weyl_att[i] for i in xa], color=c["s2"], lw=2.2, marker="o", ms=7)
    ax.plot(x, kn, color=c["s1"], lw=2.4, marker="o", ms=7)
    for i, v in enumerate(kn):
        ax.annotate(f"{v}", (i, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10, color=c["ink"],
                    fontweight="bold")
    for i in xa[2:]:
        ax.annotate(f"{weyl_att[i]}", (i, weyl_att[i]), xytext=(0, -19), textcoords="offset points", ha="center",
                    fontsize=10, color=c["ink"], fontweight="bold")
    for i in range(2, len(G)):
        ax.annotate(f"{weyl_rank[i]}", (i, weyl_rank[i]), xytext=(0, -19), textcoords="offset points", fontsize=9.5,
                    color=c["ink2"], ha="center")
    ax.set_xticks(x, [f"γ = {g:g}" for g in G]); ax.set_ylim(0, 225); ax.set_xlim(-0.3, len(G) - 0.7)
    ax.set_ylabel("samples / directions (of 200)", fontsize=10)
    ax.spines["left"].set_visible(False)
    lab = [(kn[-1], c["s1"], "re-identified by an\nattacker who knows n"),
           (weyl_rank[-1], c["ink2"], "directions kept by\nthe Weyl rank rule")]
    for yv, col, txt in lab:
        ax.annotate(txt, (len(G) - 1, yv), xytext=(28, 0), textcoords="offset points", va="center", fontsize=10,
                    color=c["ink"], annotation_clip=False)
        ax.plot([len(G) - 1 + 0.08, len(G) - 1 + 0.2], [yv, yv], color=col, lw=2.2, clip_on=False)
    ax.annotate("re-identified by the\nWeyl-rank attacker", (xa[-1], weyl_att[xa[-1]]), xytext=(-16, 0),
                textcoords="offset points", fontsize=10, color=c["ink"], ha="right", va="center")
    save(fig, "chart-gamma", t)


# ================================================================ 3. noise
def chart_noise(t):
    c = style(t)
    S = sorted(s for s in noise if s > 0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.1, hspace=0.18)
    header(fig, c, "Noise stops reconstruction long before it stops membership",
           "Client memory of 50 images plus symmetric Gaussian noise E = σ·s̄·(N + Nᵀ)/√2.")
    ser = [("recon", c["s1"], "reconstructed\n(τ ≤ 0.02)"), ("mw", c["s2"], "members found,\nWeyl rank"),
           ("mk", c["s3"], "members found,\nattacker knows n")]
    hgrid(a1, c)
    for k, col, name in ser:
        pts = [(s, noise[s][k]) for s in S if k in noise[s]]
        a1.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2.3, marker="o", ms=5.5)
        xe, ye = pts[-1] if k != "recon" else pts[-1]
        lx = {"recon": (pts[-1][0], 0), "mw": (S[-1], noise[S[-1]]["mw"]), "mk": (S[-1], noise[S[-1]]["mk"])}[k]
    hs = [plt.Line2D([], [], color=col, lw=2.6, marker="o", ms=5.5) for _, col, _ in ser]
    a1.legend(hs, ["reconstructed (τ ≤ 0.02)", "members found, Weyl rank", "members found, attacker knows n"],
              loc="upper left", bbox_to_anchor=(0.0, 1.32), ncol=3, frameon=False, fontsize=10.2, handlelength=1.8,
              columnspacing=1.4)
    a1.set_ylim(-3, 62); a1.set_yticks([0, 10, 20, 30, 40, 50]); a1.set_ylabel("of 50 private images", fontsize=10); a1.spines["left"].set_visible(False)
    a1.axvspan(1e-3, 1e-2, color=c["s2"], alpha=0.08, lw=0)
    a1.text(3.2e-3, 61, "no reconstruction,\nmembership leaks", ha="center", va="top", fontsize=9.5, color=c["ink2"])
    A = [(s, noise[s]["acc"]) for s in S if "acc" in noise[s]]
    hgrid(a2, c)
    a2.plot([p[0] for p in A], [p[1] for p in A], color=c["ink2"], lw=2.0, marker="o", ms=4.5)
    a2.axvline(12.8, color=c["ink2"], lw=1, ls=(0, (3, 3)))
    a2.text(12.8 * 0.75, 85.3, "DP (ε = 1) needs σ ≈ 12.8 →", ha="right", va="top", fontsize=9.5, color=c["ink2"])
    a2.set_ylim(72, 86); a2.set_yticks([75, 80, 85]); a2.set_ylabel("test accuracy %", fontsize=10)
    a2.spines["left"].set_visible(False)
    a2.set_xscale("log"); a2.set_xlim(5e-9, 14); a2.set_xlabel("noise level σ (relative to the median ‖φ‖²)", fontsize=10)
    save(fig, "chart-noise", t)


# ================================================================ 4. capacity
def chart_capacity(t):
    c = style(t)
    N = sorted(cap)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.1, hspace=0.2)
    header(fig, c, "The span pins the samples down up to n* = D − d = 316",
           "d = 196, D = 512. Information says yes until 316; the algorithm finds them up to about 200–250.")
    hgrid(a1, c)
    a1.plot(N, [cap[n] for n in N], color=c["s1"], lw=2.4, marker="o", ms=5)
    a1.axvline(316, color=c["ink2"], lw=1, ls=(0, (3, 3)))
    a1.text(322, 0.085, "n* = 316\nnull space opens", fontsize=9.5, color=c["ink2"], va="top")
    a1.set_ylabel("smallest singular value", fontsize=10); a1.set_ylim(-0.005, 0.11); a1.spines["left"].set_visible(False)
    hgrid(a2, c)
    for mm, col, name in ((sla, c["s1"], "single SLA trial,\nno prior"), (pub, c["s2"], "single SLA trial,\npublic start")):
        k = sorted(mm); a2.plot(k, [mm[n] for n in k], color=col, lw=2.3, marker="o", ms=5)
    a2.axvline(316, color=c["ink2"], lw=1, ls=(0, (3, 3)))
    for n, v, txt in ((100, 100, "100/100, no prior"), (200, 100, "200/200, public start")):
        a2.plot([n], [v], marker="*", ms=15, color=c["s3"], mec="none", zorder=5)
        a2.annotate(txt, (n, v), xytext=(11, 8), textcoords="offset points", fontsize=9.5, color=c["ink"], va="center")
    a2.plot([250], [100 * 18 / 250], marker="*", ms=15, mfc="none", mec=c["s3"], mew=1.4, zorder=5)
    a2.annotate("18/250, cut at 10.5 h", (250, 100 * 18 / 250), xytext=(-14, 4), ha="right", textcoords="offset points", fontsize=9.5,
                color=c["ink"])
    hs = [plt.Line2D([], [], color=c["s1"], lw=2.4, marker="o", ms=5), plt.Line2D([], [], color=c["s2"], lw=2.4, marker="o", ms=5),
          plt.Line2D([], [], ls="none", marker="*", ms=13, color=c["s3"])]
    a2.legend(hs, ["single SLA trial, no prior", "single SLA trial, public start", "full peeling run"], loc="upper right",
              frameon=False, fontsize=9.8)
    a2.set_ylim(-6, 112); a2.set_yticks([0, 50, 100]); a2.set_ylabel("success %", fontsize=10)
    a2.spines["left"].set_visible(False); a2.set_xlim(35, 460); a2.set_xlabel("private samples n in the memory", fontsize=10)
    save(fig, "chart-capacity", t)


# ================================================================ SVG: hero with stat cards, pipeline
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ================================================================ teaser: private images → memory → recovered
def mosaic(arr, n=10, gap=2, val=1.0):
    t = 28
    M = np.full((n * t + (n - 1) * gap, n * t + (n - 1) * gap), val)
    for i in range(n * n):
        r, q = divmod(i, n)
        M[r * (t + gap): r * (t + gap) + t, q * (t + gap): q * (t + gap) + t] = arr[i].reshape(28, 28)
    return M


def teaser(t):
    from matplotlib.colors import LinearSegmentedColormap
    c = style(t)
    z = np.load(os.path.join(E9, "demo_images.npz"), allow_pickle=False)
    td = np.load(os.path.join(AS, "teaser_data.npz"), allow_pickle=False)
    o, r = z["original"], z["recovered"]
    lo, hi = o.min(), o.max()
    nrm = lambda a: (a - lo) / (hi - lo)
    gapval = 1.0 if t == "light" else 0.0
    fig = plt.figure(figsize=(12, 4.6))
    def title(x, num, a, b):
        fig.text(x, 0.93, f"{num}", fontsize=13, fontweight="bold", color=c["accent"], ha="left", va="top")
        fig.text(x + 0.022, 0.93, a, fontsize=14, fontweight="bold", color=c["ink"], ha="left", va="top")
        fig.text(x, 0.855, b, fontsize=10.5, color=c["ink2"], ha="left", va="top")
    a1 = fig.add_axes([0.012, 0.04, 0.275, 0.74]); a1.imshow(mosaic(nrm(o), val=gapval), cmap="gray", vmin=0, vmax=1)
    a1.axis("off"); title(0.012, "1", "100 private images", "trained on, then thrown away")
    ramp = ["#f2f7fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"] if t == "light" else \
           ["#0d1117", "#0f2a52", "#1757ac", "#2370cd", "#519ced", "#b6d5f8"]
    cm = LinearSegmentedColormap.from_list("ramp", ramp)
    C = td["C_crop"].astype(np.float64)
    a2 = fig.add_axes([0.37, 0.31, 0.26, 0.47])
    a2.imshow(np.log10(np.abs(C) + 1e-3 * np.abs(C).max()), cmap=cm, interpolation="nearest", aspect="auto")
    a2.set_xticks([]); a2.set_yticks([])
    for sp in a2.spines.values():
        sp.set_visible(True); sp.set_color(c["border"])
    title(0.37, "2", "what the attacker holds", "C = ΦᵀΦ, 4096 × 4096 (corner shown)")
    a3 = fig.add_axes([0.37, 0.05, 0.26, 0.19])
    ev = td["eig"][:180] / td["eig"][0]
    a3.semilogy(np.arange(1, 101), ev[:100], color=c["s1"], lw=2)
    a3.semilogy(np.arange(101, 181), np.maximum(ev[100:], 1e-17), color=c["s2"], lw=2)
    a3.axvline(100.5, color=c["ink2"], lw=0.8, ls=(0, (3, 3)))
    a3.set_ylim(1e-17, 3); a3.set_yticks([1, 1e-8, 1e-16], ["1", "10⁻⁸", "10⁻¹⁶"], fontsize=8.5)
    a3.set_xticks([1, 100, 180], ["1", "100", "180"], fontsize=8.5)
    a3.text(96, 1e-9, "100 eigenvalues", ha="right", fontsize=9, color=c["ink"])
    a3.text(106, 1e-12, "then a cliff of 12 orders", ha="left", fontsize=9, color=c["ink"])
    a3.spines["left"].set_visible(False)
    a4 = fig.add_axes([0.713, 0.04, 0.275, 0.74]); a4.imshow(mosaic(nrm(r), val=gapval), cmap="gray", vmin=0, vmax=1)
    a4.axis("off"); title(0.713, "3", "all 100 recovered", "max relative error 1.0·10⁻¹², 73 s")
    for x, lab in ((0.3285, "train"), (0.6715, "attack")):
        fig.patches.append(matplotlib.patches.FancyArrowPatch((x - 0.025, 0.45), (x + 0.025, 0.45), transform=fig.transFigure,
                           arrowstyle="-|>", mutation_scale=22, lw=2.2, color=c["accent"]))
        fig.text(x, 0.50, lab, ha="center", va="bottom", fontsize=10.5, color=c["ink"], fontweight="bold")
    fig.savefig(os.path.join(AS, f"teaser-{t}.png"), dpi=200, transparent=True)
    plt.close(fig)


def highlights(t):
    c = TH[t]; W, H = 1200, 168
    cards = [("100 / 100", "images from a direct memory", "relative error 10⁻¹²", c["s1"]),
             ("200 / 200", "ACIL samples re-identified", "0 wrong · every phase · γ ≥ 1", c["s1"]),
             ("183–197", "of 200 with a tiny γ", "if the attacker knows n", c["s2"]),
             ("50 / 50", "members found under noise", "that stops reconstruction", c["s3"])]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{SANS}">']
    cw, gap = 285, 20
    for i, (big, l1, l2, col) in enumerate(cards):
        x = 2 + i * (cw + gap)
        o += [f'<rect x="{x}" y="2" width="{cw}" height="{H - 4}" rx="14" fill="{c["card"]}" stroke="{c["border"]}"/>',
              f'<rect x="{x + 22}" y="26" width="34" height="5" rx="2.5" fill="{col}"/>',
              f'<text x="{x + 22}" y="80" font-size="40" font-weight="800" fill="{c["ink"]}">{esc(big)}</text>',
              f'<text x="{x + 22}" y="114" font-size="17.5" fill="{c["ink"]}">{esc(l1)}</text>',
              f'<text x="{x + 22}" y="140" font-size="15.5" fill="{c["ink2"]}">{esc(l2)}</text>']
    o.append("</svg>")
    open(os.path.join(AS, f"highlights-{t}.svg"), "w", encoding="utf-8").write("\n".join(o))


def pipeline(t):
    c = TH[t]; W, H = 1200, 330
    steps = [("Snapshots", "Rₖ₋₁ and Rₖ", "two checkpoints", c["ink2"]),
             ("Difference", "ΔA = Σ φᵢφᵢᵀ", "linear systems", c["s1"]),
             ("Span", "eigenvectors V", "eigenvalues · Weyl", c["s1"]),
             ("Pattern", "LP vertex / SLA", "linear programming", c["s2"]),
             ("Input", "least squares", "normal equations", c["s1"]),
             ("Deflate", "L ← L − ββᵀ", "verify · rank − 1", c["s3"])]
    bw, gap, y = 172, 22, 40
    x0 = (W - (6 * bw + 5 * gap)) / 2
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{SANS}">',
         '<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{c["ink2"]}"/></marker>'
         '<marker id="b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{c["s3"]}"/></marker></defs>']
    for i, (a, b, topic, col) in enumerate(steps):
        x = x0 + i * (bw + gap)
        o += [f'<rect x="{x}" y="{y}" width="{bw}" height="150" rx="16" fill="{col}" fill-opacity="0.08" stroke="{col}" stroke-opacity="0.55" stroke-width="1.6"/>',
              f'<circle cx="{x + 32}" cy="{y + 34}" r="16" fill="{col}"/>',
              f'<text x="{x + 32}" y="{y + 40}" font-size="15" font-weight="800" text-anchor="middle" fill="#ffffff">{i + 1}</text>',
              f'<text x="{x + 18}" y="{y + 84}" font-size="20" font-weight="800" fill="{c["ink"]}">{esc(a)}</text>',
              f'<text x="{x + 18}" y="{y + 112}" font-size="16.5" fill="{c["ink"]}">{esc(b)}</text>',
              f'<text x="{x + 18}" y="{y + 136}" font-size="14" fill="{c["ink2"]}">{esc(topic)}</text>']
        if i < 5:
            o.append(f'<line x1="{x + bw + 3}" y1="{y + 75}" x2="{x + bw + gap - 3}" y2="{y + 75}" stroke="{c["ink2"]}" stroke-width="2" marker-end="url(#a)"/>')
    xs, xe = x0 + 5 * (bw + gap) + bw / 2, x0 + 2 * (bw + gap) + bw / 2
    o += [f'<path d="M{xs},{y + 154} C{xs},{y + 215} {xe},{y + 215} {xe},{y + 158}" fill="none" stroke="{c["s3"]}" stroke-width="2.4" marker-end="url(#b)"/>',
          f'<text x="{(xs + xe) / 2}" y="{y + 238}" font-size="16.5" text-anchor="middle" fill="{c["ink"]}">one sample found → rank − 1 → repeat until the span is empty</text>']
    lx = x0
    for col, name in ((c["s1"], "linear algebra"), (c["s2"], "linear programming"), (c["s3"], "verification + deflation")):
        o += [f'<circle cx="{lx + 7}" cy="{H - 22}" r="7" fill="{col}"/>',
              f'<text x="{lx + 22}" y="{H - 16}" font-size="15" fill="{c["ink2"]}">{name}</text>']
        lx += 40 + 9 * len(name)
    o.append("</svg>")
    open(os.path.join(AS, f"pipeline-{t}.svg"), "w", encoding="utf-8").write("\n".join(o))


# ================================================================ GIF and ghost picture
def fonts():
    try:
        b = "/usr/share/fonts/truetype/dejavu/"
        return (ImageFont.truetype(b + "DejaVuSans-Bold.ttf", 30), ImageFont.truetype(b + "DejaVuSans.ttf", 15),
                ImageFont.truetype(b + "DejaVuSans-Bold.ttf", 15))
    except OSError:
        f = ImageFont.load_default(); return f, f, f


def peeling_gif(t):
    z = np.load(os.path.join(E9, "demo_images.npz"), allow_pickle=False)
    orig, rec = z["original"], z["recovered"]
    lo, hi = orig.min(), orig.max()
    q = lambda a: np.clip(np.round(255 * (a - lo) / (hi - lo)), 0, 255).astype(np.uint8)
    err = np.linalg.norm(rec - orig, axis=1) / np.linalg.norm(orig, axis=1)
    big, txt, bold = fonts()
    S, P, G = 40, 4, 10
    gx, gy = 24, 24
    side = gx + G * (S + P) + 24
    W, H = side + 300, gy + G * (S + P) + 20
    blue, ink, ink2, bg, slot = ((37, 125, 224), (31, 35, 40), (89, 99, 110), (255, 255, 255), (234, 238, 242)) if t == "light" else \
        ((51, 140, 237), (240, 246, 252), (145, 152, 161), (13, 17, 23), (33, 38, 45))
    tiles = [Image.fromarray(q(a).reshape(28, 28)).resize((S, S), Image.NEAREST).convert("RGB") for a in rec]
    frames = []
    for k in list(range(0, 101, 2)):
        im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
        for i in range(100):
            x, y = gx + (i % G) * (S + P), gy + (i // G) * (S + P)
            if i < k:
                im.paste(tiles[i], (x, y))
            else:
                d.rounded_rectangle([x, y, x + S - 1, y + S - 1], radius=6, fill=slot)
        d.text((side, 34), "PEELING A MEMORY", fill=blue, font=bold)
        d.text((side, 72), f"{k}/100", fill=ink, font=big)
        d.text((side, 110), "private images recovered", fill=ink2, font=txt)
        d.text((side, 160), f"{100 - k}", fill=ink, font=big)
        d.text((side, 198), "rank of the memory left", fill=ink2, font=txt)
        d.rounded_rectangle([side, 232, side + 250, 242], radius=5, fill=slot)
        if k:
            d.rounded_rectangle([side, 232, side + int(250 * k / 100), 242], radius=5, fill=blue)
        d.text((side, 280), f"{(err[:k].max() if k else 0):.1e}", fill=ink, font=big)
        d.text((side, 318), "worst ‖x̂ − x‖ / ‖x‖ so far", fill=ink2, font=txt)
        d.text((side, 372), "eigendecomposition + LP", fill=ink2, font=txt)
        d.text((side, 394), "+ least squares, 73 s", fill=ink2, font=txt)
        frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    durs = [700] + [80] * (len(frames) - 2) + [2600]
    frames[0].save(os.path.join(AS, f"peeling-{t}.gif"), save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)


def ghosts(t):
    g = np.load(os.path.join(E9, "linear_ghosts.npz"), allow_pickle=False)
    o, gh = g["original"][:8], g["ghost"][:8]
    lo, hi = min(o.min(), gh.min()), max(o.max(), gh.max())
    q = lambda a: np.clip(np.round(255 * (a - lo) / (hi - lo)), 0, 255).astype(np.uint8)
    big, txt, bold = fonts()
    S, P, L = 64, 8, 230
    W, H = L + 8 * (S + P) + 16, 2 * (S + P) + 40
    bg, ink, ink2 = ((255, 255, 255), (31, 35, 40), (89, 99, 110)) if t == "light" else ((13, 17, 23), (240, 246, 252), (145, 152, 161))
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    for r, (arr, a, b) in enumerate(((o, "real images X", "the private data"), (gh, "ghosts OX", "same memory, rotated"))):
        y = 20 + r * (S + P)
        d.text((20, y + 12), a, fill=ink, font=bold); d.text((20, y + 34), b, fill=ink2, font=txt)
        for i in range(8):
            im.paste(Image.fromarray(q(arr[i]).reshape(28, 28)).resize((S, S), Image.NEAREST).convert("RGB"), (L + i * (S + P), y))
    im.save(os.path.join(AS, f"ghosts-{t}.png"))


for t in ("light", "dark"):
    chart_tolerance(t); chart_gamma(t); chart_noise(t); chart_capacity(t); teaser(t); highlights(t); pipeline(t)
    peeling_gif(t); ghosts(t)
print("ok:", sorted(os.listdir(AS)))
