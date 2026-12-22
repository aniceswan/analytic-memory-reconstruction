"""Isi placeholder di template hasil E9 dengan tabel dari results_*.json, lalu sambungkan ke README.md.
Pemakaian: python3 fill_readme.py readme_template_e9.md   (mengganti bagian '## Hasil ...' terakhir di README;
RESULTS_LOG.md ikut diperbarui. Tanpa ../README.md, RESULTS_LOG.md sendiri yang diperbarui)."""
import os, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "RESULTS_LOG.md")
README = os.path.join(os.path.dirname(HERE), "README.md")    # the author's full local README (E1–E9), if present
if not os.path.exists(README):
    README = LOG                                             # in a clone of the repository: update the log itself


def J(name):
    p = os.path.join(HERE, f"results_{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(v):
    if v is None:
        return "–"
    m, e = f"{v:.1e}".split("e")
    return f"{m}·10{str(int(e)).translate(SUP)}"


def merged(*names):
    m = {}
    for nm in names:
        for r in (J(nm) or []):
            m[r["n"]] = r
    return m


phase = {r["n"]: r for r in J("phase")}
sla, pub = merged("phase_sla", "phase_sla_hi"), merged("phase_sla_public", "phase_sla_public_hi")
rows = ["  | n | σ_min orakel | LP+PALS (kupas penuh) | SLA tanpa prior (per percobaan) | SLA awal citra publik (per percobaan) |",
        "  |---|---|---|---|---|"]
for n in sorted(set(phase) | set(sla) | set(pub)):
    p = phase.get(n)
    a, b = sla.get(n), pub.get(n)
    fa = f"{a['true']}/{a['K']} asli, {a['wrong']} salah ({a['t']:.0f} s/perc.)" if a else "–"
    fb = f"{b['true']}/{b['K']} asli, {b['wrong']} salah ({b['t']:.0f} s/perc.)" if b else "–"
    sm = f"{p['sigma_min_oracle']:.3g}" if p else "–"
    lp = f"{p['recovered']}/{n}" if p else "–"
    rows.append(f"  | {n} | {sm} | {lp} | {fa} | {fb} |")
PHASE_TABLE = "\n".join(rows)

peel = []
for nm, lab in [("phase2_vertex", "tanpa prior"), ("phase2_public", "awal citra publik")]:
    for r in (J(nm) or []):
        peel.append(f"  - {lab}, n = {r['n']}: **{r['recovered']}/{r['n']} pulih eksak**, {r['wrong_verified']} salah, "
                    f"galat maks {sci(r['max_err_exact'])}, waktu {r['time'] / 60:.0f} menit "
                    f"({r['via_sla']} lewat SLA, {r['via_lp']} lewat LP setelah deflasi mengecilkan n). Algoritma lama: 0/{r['n']}.")
PEEL_LINES = "\n".join(peel) if peel else "  - (belum ada)"

ae = ["  | fase | n | γ | λ_min/λ_max ΔA | galat ΔA | η | bocor < 1% | bocor < 10% | re-identifikasi | waktu (batas 12–15 menit) |",
      "  |---|---|---|---|---|---|---|---|---|---|"]
a3 = J("acil_embed3")
if a3:
    for r in a3["rows"]:
        ae.append(f"  | {r['config']} | {r['n']} | {a3['gamma']:g} | {sci(r['true_lambda_ratio'])} | {sci(r['dA_rel_error'])} | "
                  f"{r['eta']:.2g} | {r['lt_1pct']} | {r['lt_10pct']} | **{r['reidentified']}/{r['n']}** | {r['time']:.0f} s |")
a2 = J("acil_embed2")
if a2:
    for r in a2["rows"]:
        ae.append(f"  | 1kelas_n200 | 200 | {r['gamma']:g} | {sci(r['true_lambda_ratio'])} | {sci(r['dA_rel_error'])} | "
                  f"{r['eta']:.2g} | {r['lt_1pct']} | {r['lt_10pct']} | **{r['reidentified']}/200** | {r['time']:.0f} s |")
ACIL_EMBED_TABLE = "\n".join(ae)
al = J("acil_embed3_long")
if al and al["rows"]:
    r = al["rows"][0]
    ACIL_LONG = (f"    - **{r['config']}, γ = 10, batas {al['budget'] / 60:.0f} menit: {r['reidentified']}/{r['n']} citra latih teridentifikasi ulang** "
                 f"di antara 60.000 kandidat; {r['lt_1pct']} dengan galat embedding < 1% dan {r['lt_10pct']} < 10% (median {sci(r['median_err'])}). "
                 f"Waktu {r['time'] / 60:.0f} menit di CPU laptop.\n"
                 f"    - Serangan berhenti sendiri setelah {r['rej_span']} kegagalan beruntun dengan sisa rank {r['remaining_rank']}. "
                 f"Sebelumnya tidak ada satu pun penolakan. Dari {r['verified']} kandidat yang lolos verifikasi, "
                 f"{r['reidentified']} menunjuk sampel fase yang berbeda; sisanya ({r['verified'] - r['reidentified']}) adalah duplikat atau salah cocok "
                 f"(tidak dipisahkan di log). Jadi presisi ≥ {100 * r['reidentified'] / r['verified']:.1f}%.")
else:
    ACIL_LONG = "    - Percobaan panjang 5kelas_n200 (batas 2 jam): masih berjalan saat README ini ditulis."

nz = J("noise2"); acc = {r["sigma_rel"]: r for r in (J("noise2_acc") or [])}
nt = ["| σ / median‖φ‖² | η | rank | bocor eksak (<10⁻⁶) | bocor < 1% | bocor < 10% | diterima tapi salah | akurasi (γ pembela) | akurasi (γ=10 tetap) |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in nz:
    a = acc.get(r["sigma_rel"])
    nt.append(f"| {r['sigma_rel']:g} | {r['eta']:.1e} | {r['rank_est']} | {r['n_err_lt_1e6']}/50 | {r['n_err_lt_1e2']}/50 | "
              f"{r['n_err_lt_1e1']}/50 | {r['wrong_gt_1e1']} | {100 * a['acc_test_tuned']:.2f}% | {100 * a['acc_test_fixed']:.2f}% |"
              if a else f"| {r['sigma_rel']:g} | {r['eta']:.1e} | {r['rank_est']} | {r['n_err_lt_1e6']}/50 | {r['n_err_lt_1e2']}/50 | "
              f"{r['n_err_lt_1e1']}/50 | {r['wrong_gt_1e1']} | – | – |")
NOISE_TABLE = "\n".join(nt)

import glob
kr = [json.load(open(q)) for q in glob.glob(os.path.join(HERE, "kaggle_out", "acil", "results_acil_long_*.json"))]
kr.sort(key=lambda r: (r["config"] != "5kelas_n200", -r["gamma"]))
ak = ["  | fase | γ | cond | rank Weyl | η | kandidat | **benar (re-id)** | salah tunjuk | duplikat | presisi | < 1% | < 10% | median galat | berhenti | waktu |",
      "  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in kr:
    ak.append(f"  | {r['config']} | {r['gamma']:g} | {sci(r['cond'])} | {r['rank_weyl']}/{r['n']} | {r['eta']:.2f} | {r['verified']} | "
              f"**{r['cand_benar']}/{r['n']}** | {r['cand_salah']} | {r['cand_duplikat']} | {100 * r['precision']:.0f}% | "
              f"{r['lt_1pct']} | {r['lt_10pct']} | {100 * r['median_err']:.1f}% | {r['stop']} | {r['time'] / 60:.0f} mnt |")
ACIL_KAGGLE = "\n".join(ak) if kr else "  (belum ada)"


def pct(v):
    """Galat relatif: persen bila ≥ 0.1%, notasi ilmiah bila lebih kecil."""
    return f"{100 * v:.1f}%" if v >= 1e-3 else sci(v)


def acil_max_rows(ratio=0.5):
    """Hasil run acil_max (kaggle_out/acilmax*/<kernel>/) + uji rasio d1/d2 dari sisi penyerang (tanpa kunci jawaban)."""
    import numpy as np
    best = {}
    for fp in glob.glob(os.path.join(HERE, "kaggle_out", "acilmax*", "*", "results_acilmax_*.json")):
        r = json.load(open(fp))
        cp = glob.glob(os.path.join(os.path.dirname(fp), "cands_acilmax_*.npz"))
        if cp:
            z = np.load(cp[0], allow_pickle=False)
            kind, rr = z["kind"], z["d1"] / z["d2"]
            pos, a = kind == "benar", rr < ratio
            r.update(ratio_acc=int(a.sum()), ratio_ok=int(pos[a].sum()), ratio_wrong=int((kind[a] == "salah").sum()),
                     ratio_dup=int((kind[a] == "duplikat").sum()), ratio08_wrong=int((kind[rr < 0.8] == "salah").sum()))
            P, N = rr[pos], rr[~pos]
            r["auc"] = float((P[:, None] < N[None]).mean() + 0.5 * (P[:, None] == N[None]).mean()) if len(P) and len(N) else None
        key = (r["config"], r["gamma"], r["tolcap"])            # run yang dilanjutkan: ambil sesi terakhir
        if key not in best or r.get("sessions", 1) > best[key].get("sessions", 1):
            best[key] = r
    return sorted(best.values(), key=lambda r: (r["config"] != "5kelas_n200", -r["gamma"], -r["tolcap"]))


mr = acil_max_rows()
am = ["  | fase | γ | tol | rank Weyl | η | kandidat | **benar (re-id)** | salah tunjuk | duplikat | presisi | **uji rasio d₁/d₂ < 0.5: benar/diterima** | < 1% | < 10% | median galat | berhenti | waktu |",
      "  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in mr:
    extra = ", ".join(x for x in (f"{r['ratio_wrong']} salah" if r.get("ratio_wrong") else "",
                                  f"{r['ratio_dup']} duplikat" if r.get("ratio_dup") else "") if x)
    ratio = f"**{r['ratio_ok']}/{r['ratio_acc']}**" + (f" ({extra})" if extra else "") if "ratio_acc" in r else "–"
    left = f" (sisa rank {r['remaining_rank']})" if r.get("remaining_rank") else ""
    am.append(f"  | {r['config']} | {r['gamma']:g} | {r['tol']:g} | {r['rank_weyl']}/{r['n']} | {r['eta']:.2f} | {r['verified']} | "
              f"**{r['cand_benar']}/{r['n']}** | {r['cand_salah']} | {r['cand_duplikat']} | {100 * r['precision']:.1f}% | {ratio} | "
              f"{r['lt_1pct']} | {r['lt_10pct']} | {pct(r['median_err'])} | {r['stop']}{left} | {r['time'] / 60:.0f} mnt |")
ACIL_MAX ="\n".join(am) if mr else "  (belum ada)"
if mr:
    done = [r for r in mr if r["stop"] != "batas waktu sesi (bisa dilanjutkan)"]
    early = [r["rej_sla"] + r["rej_span"] + r["rej_cert"] - r["max_fail"] for r in done if r["stop"] == "gagal beruntun"]
    aucs = [r["auc"] for r in mr if r.get("auc") is not None]
    wrong = sum(r.get("ratio_wrong", 0) for r in mr)
    oks = [r["ratio_ok"] for r in mr if "ratio_ok" in r]
    dups = sum(r.get("ratio_dup", 0) for r in mr)
    w08 = [r["ratio08_wrong"] for r in mr if "ratio08_wrong" in r]
    ACIL_MAX_NOTES = "\n".join([
        f"  - **Semua {len(done)} dari {len(mr)} run berhenti sendiri** ({', '.join(sorted(set(r['stop'] for r in done)))}) dalam satu sesi "
        f"({min(r['time'] for r in done) / 3600:.1f}–{max(r['time'] for r in done) / 3600:.1f} jam). Jadi angka ini batas algoritmanya, bukan batas waktu.",
        f"  - **max_fail 300 tidak menambah apa pun dibanding 60.** Di setiap run, penolakan sebelum rentetan gagal terakhir hanya "
        f"{min(early)}–{max(early)} kali, tidak pernah 60 beruntun. Run-nya deterministik (seed tetap), jadi dengan batas 60 run akan berhenti di titik yang persis sama. "
        f"Ini menguatkan bahwa \"gagal beruntun\" memang tembok sungguhan, bukan nasib buruk." if early else "",
        f"  - **Uji rasio: penyerang bisa menyaring sendiri.** Untuk setiap kandidat, penyerang menghitung d₁/d₂, yaitu jarak ke tetangga terdekat "
        f"dibagi jarak ke tetangga kedua di kumpulan 60.000 kandidat, tanpa kunci jawaban. Rasio ini memisahkan kandidat benar dari yang tidak "
        f"dengan AUC {min(aucs):.2f}–{max(aucs):.2f}. Dengan aturan d₁/d₂ < 0.5, **salah tunjuk total di {len(mr)} run = {wrong}**, dan "
        f"{min(oks)}–{max(oks)} citra latih per run teridentifikasi ulang tanpa salah tunjuk. "
        + (f"Yang lolos selain itu hanya {dups} duplikat, dan duplikat mudah dikenali karena menunjuk citra yang sama dengan kandidat lain. " if dups else "")
        + f"Catatan jujur: ambang 0.5 dipilih setelah melihat data. Pada ambang 0.8 masih ada {min(w08)}–{max(w08)} salah tunjuk per run.",
    ]).replace("\n\n", "\n")
else:
    ACIL_MAX_NOTES = ""
nl = []
def p10(v):
    m, e = f"{v:.1e}".split("e")
    return f"10{str(int(e)).translate(SUP)}" if m == "1.0" else sci(v)


NOISE_RUNS = [json.load(open(q)) for q in glob.glob(os.path.join(HERE, "kaggle_out", "noise*", "**", "results_noise_long_s*.json"),
                                                   recursive=True)]
nl = ["  | σ / median‖φ‖² | rank Weyl | tol dipakai | **re-id benar** | salah tunjuk / duplikat | < 1% | < 10% | median galat | berhenti | waktu |",
      "  |---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(NOISE_RUNS, key=lambda r: (r["sigma_rel"], -r["tol"])):
    reid = f"**{r.get('cand_benar', 0)}/50**" if ("cand_benar" in r or r["verified"] == 0) else "–"
    bad = f"{r.get('cand_salah', 0)} / {r.get('cand_duplikat', 0)}"
    med = f"{100 * r['median_err']:.2f}%" if r.get("median_err") is not None else "–"
    nl.append(f"  | {p10(r['sigma_rel'])} | {r['rank_est']} | {r['tol']:.3g}{' (batas 0.02)' if r.get('tolcap') else ''} | {reid} | {bad} | "
              f"{r['n_err_lt_1e2']}/50 | {r['n_err_lt_1e1']}/50 | {med} | {r['stop']} | {r['time'] / 60:.0f} mnt |")
NOISE_LONG = "\n".join(nl) if NOISE_RUNS else "  - (belum ada)"

# --- pengupasan dua tahap (acil_repeel) ---
rp = [json.load(open(q)) for q in glob.glob(os.path.join(HERE, "kaggle_out", "repeel", "*", "results_repeel_*.json"))]
rp.sort(key=lambda r: (r["config"] != "5kelas_n200", -r["gamma"]))
rt = ["  | fase | γ | kandidat tahap 1 | putaran | yakin, dideflasi ulang (putaran akhir) | kandidat baru (putaran akhir) | **benar (re-id)** | salah tunjuk | duplikat | presisi | uji rasio d₁/d₂ < 0.5 | < 1% | < 10% | sisa rank | waktu |",
      "  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rp:
    h = r["rounds"]   # tiap putaran mulai ulang dari ΔA awal, jadi yang dihitung hanya putaran terakhir
    rt.append(f"  | {r['config']} | {r['gamma']:g} | {r['pass1_candidates']} dari {len(r['pass1_sources'])} run | {len(h)} | "
              f"{h[-1]['seeded'] if h else 0} | {h[-1]['new'] if h else 0} | **{r.get('cand_benar', 0)}/{r['n']}** | {r.get('cand_salah', 0)} | "
              f"{r.get('cand_duplikat', 0)} | {100 * r.get('precision', 0):.1f}% | {r.get('ratio_ok', 0)}/{r.get('ratio_acc', 0)} | "
              f"{r.get('lt_1pct', 0)} | {r.get('lt_10pct', 0)} | {h[-1]['remaining_rank'] if h else '–'} | "
              f"{r['time'] / 60:.0f} mnt{' (terpotong batas)' if r.get('timed_out') else ''} |")
REPEEL = "\n".join(rt) if rp else "  (sedang berjalan di Kaggle)"

# --- uji keanggotaan lewat ruang nol (memtest.py) ---
ma = J("memtest_acil") or []
seen, mt = set(), ["  | fase | γ | rank Weyl | **anggota di n teratas (dari 60.000)** | AUC | residu anggota (median / maks) | residu bukan anggota (min) | celah |",
                   "  |---|---|---|---|---|---|---|---|"]
for r in sorted(ma, key=lambda r: (r["config"] != "5kelas_n200", -r["gamma"])):
    if (r["config"], r["gamma"]) in seen:
        continue
    seen.add((r["config"], r["gamma"])); b = r["member"]
    gap = f"{b['nonmember_min'] / b['member_max']:.0f}×" if b["member_max"] < b["nonmember_min"] else "tumpang tindih"
    mt.append(f"  | {r['config']} | {r['gamma']:g} | {b['rank']}/{r['n']} | **{b['members_in_top_k']}/{r['n']}** | {b['auc']:.5f} | "
              f"{sci(b['member_med'])} / {sci(b['member_max'])} | {sci(b['nonmember_min'])} | {gap} |")
MEMTEST_ACIL = "\n".join(mt) if ma else "  (belum ada)"
if ma:
    hi = [r for r in ma if r["gamma"] >= 1]; lo = [r for r in ma if r["gamma"] < 1]
    gaps = [r["member"]["nonmember_min"] / r["member"]["member_max"] for r in hi if r["member"]["member_max"] < r["member"]["nonmember_min"]]
    same_class = ""
    sp = os.path.join(HERE, "scores_memtest_acil_1kelas-g10.npz")
    if os.path.exists(sp):
        import numpy as np
        zz = np.load(sp, allow_pickle=False)
        o = np.argsort(np.where(zz["member"], np.inf, zz["resid"].astype(float)))[:20]
        cls = set(zz["label"][o].tolist()); mcls = set(zz["label"][zz["member"]].tolist())
        if cls == mcls and len(cls) == 1:
            same_class = (" Kemiripan kelas pun tidak mengecoh: pada 1kelas_n200 γ = 10, 20 bukan anggota dengan residu terkecil semuanya "
                          "citra dari kelas yang sama dengan anggota (sandal), tetapi tetap terpisah jauh.")
    note = [f"  - **Pada γ ≥ 1 semua anggota ({', '.join(sorted({str(r['member']['members_in_top_k']) + '/' + str(r['n']) for r in hi}))}) menempati "
            f"peringkat teratas dari 60.000**, tanpa satu pun salah. Residu anggota terbesar dan residu bukan anggota terkecil terpisah "
            f"{min(gaps):.0f}–{max(gaps):.0f}×, jadi penyerang juga tahu persis di mana harus memotong." + same_class]
    for r in lo:
        mr_ = next((x for x in mr if x["config"] == r["config"] and x["gamma"] == r["gamma"]), None)
        rec = f"rekonstruksi hanya memberi {mr_['cand_benar']}/{mr_['n']}, tetapi " if mr_ else ""
        note.append(f"  - **γ = {r['gamma']:g} tidak menolong**: {rec}uji ini masih menempatkan {r['member']['members_in_top_k']}/{r['n']} anggota "
                    f"di {r['n']} peringkat teratas (AUC {r['member']['auc']:.5f}), walau rank Weyl hanya {r['member']['rank']}.")
    note.append("  - Jadi begitu penyerang punya kumpulan kandidat, **keanggotaan setiap sampel fase bocor praktis total**. "
                "Rekonstruksi LP/SLA tetap penting karena tidak butuh kumpulan kandidat dan menghasilkan embedding-nya sendiri.")
    MEMTEST_ACIL_NOTES = "\n".join(note)
    pf = [r for r in ma if r.get("pool_free", {}).get("auc") is not None]
    pfh = [r for r in pf if r["gamma"] >= 1]; pfl = [r for r in pf if r["gamma"] < 1]
    t3 = [r["pool_free"]["lt_0.001"] for r in pf]
    lo_auc = ", ".join("{:.2f}".format(r["pool_free"]["auc"]) for r in pfl)
    t3h = [r["pool_free"]["lt_0.001"] for r in pfh]
    POOLFREE = (f"  - **Skor keyakinan tanpa kumpulan kandidat.** Residu span φ(x̂) terhadap subruang sinyal awal V₀ bisa dihitung penyerang "
                f"sendiri. Skor ini memisahkan kandidat benar dari yang tidak dengan AUC {min(r['pool_free']['auc'] for r in pfh):.2f}–"
                f"{max(r['pool_free']['auc'] for r in pfh):.2f} pada γ ≥ 1"
                + (f" ({lo_auc} pada γ < 1)" if pfl else "")
                + f". Dengan ambang residu < 10⁻³, yang lolos {min(x['diterima'] for x in t3h)}–{max(x['diterima'] for x in t3h)} kandidat per run pada γ ≥ 1 "
                + ("tanpa satu pun salah tunjuk atau duplikat di semua run" if not sum(x['salah'] + x['duplikat'] for x in t3)
                   else f"dengan {sum(x['salah'] for x in t3)} salah tunjuk dan {sum(x['duplikat'] for x in t3)} duplikat di semua run")
                + ". Ambang ini juga dipilih setelah melihat data, dan cakupannya lebih kecil daripada uji rasio yang memakai kumpulan kandidat.")
else:
    MEMTEST_ACIL_NOTES = POOLFREE = ""

mn = J("memtest_noise") or []
n2 = {r["sigma_rel"]: r for r in (J("noise2") or [])}
lng = {}
for r in NOISE_RUNS:                                   # per σ: run dengan toleransi paling ketat
    if r["sigma_rel"] not in lng or r["tol"] < lng[r["sigma_rel"]]["tol"]:
        lng[r["sigma_rel"]] = r
accm = {r["sigma_rel"]: r for r in (J("noise2_acc") or []) if r["sigma_rel"] > 0 or r.get("gamma_chosen") == 10.0}
nt2 = ["  | σ / median‖φ‖² | rank Weyl | keanggotaan, rank Weyl: anggota di 50 teratas | AUC | keanggotaan, n diketahui: anggota di 50 teratas | AUC | rekonstruksi: re-id benar (galat < 1%) | akurasi (γ pembela) |",
       "  |---|---|---|---|---|---|---|---|"]
for r in mn:
    sg = r["sigma_rel"]
    if sg in lng:
        x = lng[sg]
        rec = (f"{x['cand_benar']}/50" if "cand_benar" in x else f"{x['n_err_lt_1e1']}/50") + f" ({x['n_err_lt_1e2']})"
    elif sg in n2:
        rec = ("≥ " if n2[sg]["time"] >= 0.99 * 400 else "") + f"{n2[sg]['n_err_lt_1e2']}/50"
    else:
        rec = "–"
    ac = f"{100 * accm[sg]['acc_test_tuned']:.2f}%" if sg in accm else "–"
    nt2.append(f"  | {(p10(sg) if sg < 1 else f'{sg:g}') if sg > 0 else '0'} | {r['rank_weyl']} | **{r['weyl']['members_in_top_k']}/50** | {r['weyl']['auc']:.4f} | "
               f"**{r['known_n']['members_in_top_k']}/50** | {r['known_n']['auc']:.4f} | {rec} | {ac} |")
MEMTEST_NOISE = "\n".join(nt2) if mn else "  (belum ada)"
NOISE_WINDOW = ("- **Tidak ada jendela gratis bila penyerang punya kumpulan kandidat.** Dengan batas toleransi 0.02, rekonstruksi masih memulihkan "
                "50/50 sampai σ = 10⁻⁴ dan berhenti total mulai σ = 3·10⁻⁴, tepat ketika rank Weyl turun di bawah n (41 dan 23). Penyerang yang tahu n "
                "masih memulihkan sebagian besar sampel di 3·10⁻⁴ (tabel n diketahui di atas) dan baru gagal di 10⁻³. Akurasi tetap 83.8–83.9% sampai "
                "σ = 10⁻², jadi σ = 10⁻³ menghentikan kedua penyerang rekonstruksi tanpa biaya. Tetapi pada σ = 3·10⁻⁴ uji ruang nol masih menemukan "
                "40/50 anggota (**50/50 bila n diketahui**), dan pada 10⁻³ masih 41/50 bila n diketahui (AUC 0.9998). Pada 10⁻² tidak ada anggota di 50 "
                "teratas, tetapi AUC masih 0.86, jadi keanggotaan tetap bocor secara statistik. AUC baru turun ke 0.58–0.64 pada σ = 0.1–1, dan dua tingkat "
                "ini sudah menurunkan akurasi 1.5–5 poin. Pada σ = 10 (dekat DP formal σ ≈ 12.8) AUC 0.53 dengan akurasi ~74% (−10 poin). Batasnya: uji ini "
                "hanya satu penyerang; AUC mendekati 0.5 bukan jaminan formal, hanya DP yang memberi jaminan.")

# --- penyerang yang tahu n (noise_known_n.py): subruang top-n, bukan rank Weyl ---
kn = []
for where, budget in (("kaggle_out", 10800.0), ("laptop_out", 36000.0)):
    for q in glob.glob(os.path.join(HERE, where, "noise_knownn", "results_noise_knownn_*.json")):
        r = json.load(open(q)); r["_where"], r["_budget"] = ("Kaggle, 4 run berbagi 4 vCPU" if where == "kaggle_out" else "laptop, 1 thread/run"), budget
        kn.append(r)
kt = ["  | σ / median‖φ‖² | tol | tempat (batas waktu) | diterima | **re-id benar** | salah tunjuk / duplikat | < 10% | median galat | sisa rank | berhenti | waktu |",
      "  |---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(kn, key=lambda r: (r["sigma_rel"], r["tol"], r["_budget"])):
    cut = r["remaining_rank"] > 0 and r["time"] >= 0.99 * r["_budget"]
    stop = "rank habis" if r["remaining_rank"] == 0 else ("**batas waktu → batas bawah**" if cut else "gagal beruntun")
    med = f"{100 * r['median_err']:.1f}%" if r.get("median_err") is not None else "–"
    kt.append(f"  | {p10(r['sigma_rel'])} | {r['tol']:g} | {r['_where']} ({r['_budget'] / 3600:.0f} jam) | {r['verified']} | "
              f"**{r.get('benar', 0)}/50** | {r.get('salah', 0)} / {r.get('duplikat', 0)} | {r.get('n_err_lt_1e1', 0)}/50 | {med} | "
              f"{r['remaining_rank']} | {stop} | {r['time'] / 60:.0f} mnt |")
NOISE_KNOWNN = "\n".join(kt) if kn else "  (belum ada)"

# --- ACIL γ kecil, penyerang yang tahu n (acil_known_n.py): top-n eigenpair dari ΔA, bukan rank Weyl ---
ak = []
for where, label in (("kaggle_out", "Kaggle (memori = run di atas)"), ("laptop_out", "laptop (ΔA dihitung ulang)")):
    for q in glob.glob(os.path.join(HERE, where, "acil_knownn", "**", "results_acil_knownn_*.json"), recursive=True):
        r = json.load(open(q)); r["_where"] = label
        ak.append(r)
at = ["  | tempat | γ | rank dipakai | rank Weyl | galat ΔA | tol | diterima | **benar (re-id)** | salah tunjuk / duplikat | "
      "< 1% | < 10% | median galat | sisa rank | berhenti | waktu |",
      "  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(ak, key=lambda r: (r["_where"], -r["gamma"], r["mode"], r["tol"])):
    med = f"{100 * r['median_err']:.2g}%" if r.get("median_err") is not None else "–"
    used = f"{r['rank_used']} ({'tahu n' if r['mode'] == 'known_n' else 'Weyl'})"
    at.append(f"  | {r['_where']} | {r['gamma']:g} | {used} | {r['rank_weyl']} | {sci(r['dA_rel_error'])} | {r['tol']:g} | "
              f"{r['verified']} | **{r['cand_benar']}/{r['n']}** | {r['cand_salah']} / {r['cand_duplikat']} | {r['lt_1pct']} | "
              f"{r['lt_10pct']} | {med} | {r['remaining_rank']} | {r['stop']} | {r['time'] / 60:.0f} mnt |")
ACIL_KNOWNN = "\n".join(at) if ak else "  (sedang berjalan)"

tpl = open(sys.argv[1]).read()
for k, v in [("<!-- PHASE_TABLE -->", PHASE_TABLE), ("<!-- PEEL_LINES -->", PEEL_LINES),
             ("<!-- ACIL_EMBED_TABLE -->", ACIL_EMBED_TABLE), ("<!-- ACIL_LONG -->", ACIL_LONG),
             ("<!-- NOISE_TABLE -->", NOISE_TABLE), ("<!-- NOISE_LONG -->", NOISE_LONG), ("<!-- ACIL_KAGGLE -->", ACIL_KAGGLE),
             ("<!-- ACIL_MAX -->", ACIL_MAX), ("<!-- ACIL_MAX_NOTES -->", ACIL_MAX_NOTES), ("<!-- POOLFREE -->", POOLFREE),
             ("<!-- MEMTEST_ACIL -->", MEMTEST_ACIL), ("<!-- MEMTEST_ACIL_NOTES -->", MEMTEST_ACIL_NOTES),
             ("<!-- MEMTEST_NOISE -->", MEMTEST_NOISE), ("<!-- NOISE_WINDOW -->", NOISE_WINDOW), ("<!-- REPEEL -->", REPEEL),
             ("<!-- NOISE_KNOWNN -->", NOISE_KNOWNN), ("<!-- ACIL_KNOWNN -->", ACIL_KNOWNN)]:
    assert k in tpl, k
    tpl = tpl.replace(k, v)
lines = open(README).read().split("\n")
start = max(i for i, l in enumerate(lines) if l.startswith("## Hasil"))
new = "\n".join(lines[:start]) + "\n" + tpl
open(README, "w").write(new)
if README != LOG:                                            # keep the published log in step with the local README
    i = next(k for k, l in enumerate(lines) if l.startswith("# Bagian 3"))
    head = open(LOG).read().split("\n## Latar")[0] if os.path.exists(LOG) else "# E9 results log"
    open(LOG, "w").write(head + "\n".join(new.split("\n")[i + 1:]))
print(f"README diperbarui: bagian hasil E9 mulai baris {start + 1}, total {len(new.splitlines())} baris")
