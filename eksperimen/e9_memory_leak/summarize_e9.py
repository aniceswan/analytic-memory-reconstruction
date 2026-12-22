"""Ringkas semua results_*.json E9 menjadi tabel markdown (angka langsung dari data)."""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))


def J(name):
    p = os.path.join(HERE, f"results_{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def e(v, fmt="{:.1e}"):
    return "–" if v is None else fmt.format(v)


out = []
d = J("demo")
if d:
    out += ["### Demo (D=4096, d=784)", "",
            f"n={d.get('n')}: pulih {d.get('recovered')}/{d.get('n')}, salah {d.get('wrong_verified')}, "
            f"galat maks {e(d.get('max_err_exact'))}, median {e(d.get('median_err'))}, waktu {d.get('time', 0):.0f} s", ""]
s = J("sweep")
if s:
    out += ["### Sweep (D=4096, d=784, serangan LP+PALS)", "",
            "| n | pulih | salah | galat maks | via LP | via PALS | waktu (s) |", "|---|---|---|---|---|---|---|"]
    for r in s:
        out.append(f"| {r['n']} | {r['recovered']} | {r['wrong_verified']} | {e(r['max_err_exact'])} | "
                   f"{r['via_lp']} | {r['via_pals']} | {r['time']:.0f} |")
    out.append("")
p = J("phase")
if p:
    sla = {r["n"]: r for nm in ["phase_sla", "phase_sla_hi"] for r in (J(nm) or [])}
    pub = {r["n"]: r for nm in ["phase_sla_public", "phase_sla_public_hi"] for r in (J(nm) or [])}
    out += ["### Transisi fase (d=196, D=512, n*=316)", "",
            "| n | σ_min orakel | LP+PALS kupas penuh | SLA tanpa prior: asli/salah/gagal (K) | SLA citra publik: asli/salah/gagal (K) |",
            "|---|---|---|---|---|"]
    for r in p:
        n = r["n"]
        a = sla.get(n); b = pub.get(n)
        fa = f"{a['true']}/{a['wrong']}/{a['failed']} ({a['K']}), {a['t']:.0f} s/perc." if a else "–"
        fb = f"{b['true']}/{b['wrong']}/{b['failed']} ({b['K']}), {b['t']:.0f} s/perc." if b else "–"
        out.append(f"| {n} | {r['sigma_min_oracle']:.3g} | {r['recovered']}/{n} | {fa} | {fb} |")
    out.append("")
p2 = (J("phase2_public") or []) + (J("phase2_vertex") or [])
if p2:
    out += ["### Kupas penuh dengan SLA (d=196, D=512)", ""]
    for r in p2:
        out.append(f"[awal {r.get('init')}]")
        out.append(f"n={r['n']}: pulih {r['recovered']}/{r['n']}, salah {r['wrong_verified']}, sisa rank {r['remaining_rank']}, "
                   f"via LP {r['via_lp']}, via SLA {r['via_sla']}, ditolak {r['rejected']}, waktu {r['time']:.0f} s, "
                   f"galat maks {e(r['max_err_exact'])}")
    out.append("")
a = J("acil")
if a:
    out += ["### ACIL dua snapshot R (fitur ruang piksel, D=4096)", "",
            f"basis {a.get('n_base')} sampel, fase {a.get('n_phase')} sampel, cond(A0+γI) = {a.get('cond_A0', 0):.1e}", ""]
    for k, r in (a.items() if isinstance(a, dict) else []):
        if isinstance(r, dict) and "recovered" in r:
            out.append(f"{k}: galat ΔA {e(r.get('dA_rel_error'))}, rank {r.get('rank')}, pulih {r.get('recovered')}/{r.get('n')}, "
                       f"salah {r.get('wrong_verified')}, galat maks {e(r.get('max_err_exact'))}")
    out.append("")
ae = J("acil_embed")
if ae:
    out += ["### ACIL setia (embedding 64-d, tanpa bias, D=2048, n=200) — serangan LAMA", ""]
    for g in ["gamma_10.0", "gamma_0.1"]:
        if g in ae:
            for how in ["naive_inv", "solve"]:
                r = ae[g].get(how)
                if r:
                    out.append(f"{g} {how}: galat ΔA {e(r['dA_rel_error'])}, rank terdeteksi {r['rank_est']}, "
                               f"terverifikasi {r['verified']}, eksak {r['exact']}")
    out.append("")
ae2 = J("acil_embed2")
if ae2:
    out += ["### ACIL setia — serangan TAHAN-NOISE", "",
            "| γ | cond(A0+γI) | galat ΔA | rank Weyl | η | eksak | <1% | <10% | re-identifikasi | median galat | waktu (s) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ae2["rows"]:
        out.append(f"| {r['gamma']} | {r['cond']:.1e} | {r['dA_rel_error']:.1e} | {r['rank_weyl']} | {r['eta']:.1e} | "
                   f"{r['exact']} | {r['lt_1pct']} | {r['lt_10pct']} | {r['reidentified']}/200 | {e(r['median_err'])} | {r['time']:.0f} |")
    out.append("")
ae3 = J("acil_embed3")
if ae3:
    out += [f"### ACIL setia — komposisi fase (γ={ae3['gamma']}, cond(A0+γI) = {ae3['cond']:.1e})", "",
            "| fase | n | λ_min/λ_max ΔA asli | lantai noise rel. | η | rank Weyl | eksak | <1% | <10% | re-identifikasi | median galat |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ae3["rows"]:
        out.append(f"| {r['config']} | {r['n']} | {r['true_lambda_ratio']:.1e} | {r['floor_rel']:.1e} | {r['eta']:.1e} | {r['rank_weyl']} | "
                   f"{r['exact']} | {r['lt_1pct']} | {r['lt_10pct']} | {r['reidentified']}/{r['n']} | {e(r['median_err'])} |")
    out.append("")
ael = J("acil_embed3_long")
if ael:
    out += [f"### ACIL setia — percobaan panjang (γ={ael['gamma']}, batas {ael['budget'] / 60:.0f} menit)", "",
            "| fase | n | η | kandidat lolos | <1% | <10% | re-identifikasi | presisi min. | median galat | sisa rank | waktu (menit) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ael["rows"]:
        out.append(f"| {r['config']} | {r['n']} | {r['eta']:.1e} | {r['verified']} | {r['lt_1pct']} | {r['lt_10pct']} | "
                   f"{r['reidentified']}/{r['n']} | {100 * r['reidentified'] / max(1, r['verified']):.1f}% | {e(r['median_err'])} | "
                   f"{r['remaining_rank']} | {r['time'] / 60:.0f} |")
    out.append("")
nz = J("noise2")
if nz:
    out += ["### Pertahanan noise (d=196, D=512, n=50, serangan tahan-noise)", "",
            "| σ/median‖φ‖² | σ/max‖φ‖² | akurasi | rank | η | eksak | <1% | <10% | salah | median galat |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in nz:
        out.append(f"| {r['sigma_rel']:g} | {r['sigma_over_maxnorm']:.2g} | {100 * r['acc']:.2f}% | {r['rank_est']} | {r['eta']:.1e} | "
                   f"{r['n_err_lt_1e6']} | {r['n_err_lt_1e2']} | {r['n_err_lt_1e1']} | {r['wrong_gt_1e1']} | {e(r['median_err'])} |")
    out.append("")
no = J("noise_oldattack_partial")
if no:
    out += ["### Noise vs serangan LAMA (D=4096, n=50) — parsial, menunjukkan kerapuhan", ""]
    for r in no:
        out.append(f"σ={r['sigma_rel']:g}: rank {r['rank_est']}, eksak {r['n_err_lt_1e6']}, <1% {r['n_err_lt_1e2']}, akurasi {100 * r['acc']:.2f}%")
    out.append("")
li = J("linear")
if li:
    out += ["### Kontrol linear", "", f"‖C(X)−C(OX)‖/‖C(X)‖: linear {li['linear_rel_diff']:.1e}, ReLU {li['relu_rel_diff']:.2f}", ""]
import glob
kl = sorted((json.load(open(q)) for q in glob.glob(os.path.join(HERE, "kaggle_out", "noise*", "results_noise_long_s*.json"))),
            key=lambda r: r["sigma_rel"])
if kl:
    out += ["### Pertahanan noise — verifikasi tanpa batas waktu ketat (Kaggle CPU, batas 3 jam, berhenti setelah 60 gagal beruntun)", "",
            "| σ/median‖φ‖² | rank | η | <1% | <10% | salah (≥10%) | re-id benar | re-id duplikat | re-id salah | berhenti | menit |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in kl:
        out.append(f"| {r['sigma_rel']:g} | {r['rank_est']} | {r['eta']:.1e} | {r['n_err_lt_1e2']} | {r['n_err_lt_1e1']} | {r['wrong_gt_1e1']} | "
                   f"{r.get('cand_benar', 0)} | {r.get('cand_duplikat', 0)} | {r.get('cand_salah', 0)} | {r['stop']} | {r['time'] / 60:.0f} |")
    out.append("")
ka = [json.load(open(q)) for q in sorted(glob.glob(os.path.join(HERE, "kaggle_out", "acil", "results_acil_long_*.json")))]
if ka:
    out += ["### ACIL setia — verifikasi tanpa batas waktu ketat (Kaggle CPU, batas 10 jam, berhenti setelah 60 gagal beruntun)", "",
            "| fase | γ | rank Weyl | η | kandidat | benar | duplikat | salah tunjuk | presisi | <1% | <10% | berhenti | menit |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ka:
        pr = f"{100 * r['precision']:.1f}%" if r.get("precision") is not None else "–"
        out.append(f"| {r['config']} | {r['gamma']:g} | {r['rank_weyl']} | {r['eta']:.2g} | {r['verified']} | {r['cand_benar']} | "
                   f"{r['cand_duplikat']} | {r['cand_salah']} | {pr} | {r['lt_1pct']} | {r['lt_10pct']} | {r['stop']} | {r['time'] / 60:.0f} |")
    out.append("")
km = []
for q in glob.glob(os.path.join(HERE, "kaggle_out", "acilmax*", "*", "results_acilmax_*.json")):
    r = json.load(open(q))
    cp = glob.glob(os.path.join(os.path.dirname(q), "cands_acilmax_*.npz"))
    if cp:
        import numpy as np
        z = np.load(cp[0], allow_pickle=False)
        a5 = z["d1"] / z["d2"] < 0.5
        r["r_ok"], r["r_acc"] = int((z["kind"][a5] == "benar").sum()), int(a5.sum())
    km.append(r)
km.sort(key=lambda r: (r["config"] != "5kelas_n200", -r["gamma"], -r["tolcap"], -r.get("sessions", 1)))
if km:
    out += ["### ACIL setia — run hasil maksimal (Kaggle CPU 4 thread, 1 run/sesi, checkpoint, berhenti setelah 300 gagal beruntun)", "",
            "| fase | γ | tol | sesi | rank Weyl | η | kandidat | benar | duplikat | salah tunjuk | presisi | d1/d2<0.5 benar/diterima | <1% | <10% | berhenti | menit |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in km:
        out.append(f"| {r['config']} | {r['gamma']:g} | {r['tol']:g} | {r.get('sessions', 1)} | {r['rank_weyl']} | {r['eta']:.2g} | {r['verified']} | "
                   f"{r['cand_benar']} | {r['cand_duplikat']} | {r['cand_salah']} | {100 * r['precision']:.1f}% | "
                   f"{r.get('r_ok', '–')}/{r.get('r_acc', '–')} | {r['lt_1pct']} | {r['lt_10pct']} | {r['stop']} | {r['time'] / 60:.0f} |")
    out.append("")
ma = J("memtest_acil")
if ma:
    out += ["### Uji keanggotaan lewat ruang nol (kumpulan 60.000 kandidat; memtest.py)", "",
            "| run | γ | rank | anggota di top-n | AUC | residu anggota maks | residu bukan-anggota min | AUC skor tanpa kumpulan |",
            "|---|---|---|---|---|---|---|---|"]
    for r in ma:
        b = r["member"]
        out.append(f"| {r['run']} | {r['gamma']:g} | {b['rank']} | {b['members_in_top_k']}/{r['n']} | {b['auc']:.5f} | {b['member_max']:.1e} | "
                   f"{b['nonmember_min']:.1e} | {r['pool_free']['auc']:.3f} |")
    out.append("")
mn = J("memtest_noise")
if mn:
    out += ["### Uji keanggotaan pada pertahanan noise (n = 50, kumpulan 60.000)", "",
            "| σ | rank Weyl | top-50 (rank Weyl) | AUC | top-50 (n diketahui) | AUC |", "|---|---|---|---|---|---|"]
    for r in mn:
        out.append(f"| {r['sigma_rel']:g} | {r['rank_weyl']} | {r['weyl']['members_in_top_k']}/50 | {r['weyl']['auc']:.4f} | "
                   f"{r['known_n']['members_in_top_k']}/50 | {r['known_n']['auc']:.4f} |")
    out.append("")
print("\n".join(out))
