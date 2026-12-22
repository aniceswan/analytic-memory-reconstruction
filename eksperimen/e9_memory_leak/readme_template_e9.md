## Hasil (Fashion-MNIST; semua angka dari `e9_memory_leak/results_*.json`, ringkasan otomatis: `python3 e9_memory_leak/summarize_e9.py`)

### 1. Memori langsung C = ΦᵀΦ bocor eksak (D = 4096, d = 784, fitur dengan bias)
- **Demo 100 citra privat (10 per kelas): 100/100 pulih eksak.** Galat relatif maksimum 1.0·10⁻¹², median 1.6·10⁻¹³; waktu 73 s di CPU laptop. Lihat `figures/e9_demo_reconstruction.png`.
- **Sweep algoritma lama (LP + PALS):**

  | n | pulih | salah | galat maks | waktu |
  |---|---|---|---|---|
  | 10 | 10/10 | 0 | 7.2·10⁻¹⁵ | 11 s |
  | 50 | 50/50 | 0 | 1.3·10⁻¹³ | 34 s |
  | 100 | 100/100 | 0 | 8.1·10⁻¹³ | 111 s |
  | 200 | 6/200 | 0 | 8.9·10⁻¹² | 711 s (berhenti: 40 gagal beruntun) |
  | 300 | 6/300 | 0 | 8.4·10⁻¹² | 1766 s (batas waktu) |

  Selama n ≪ D, **setiap** extreme ray kerucut {α : Vα ≥ 0} adalah sampel asli, sehingga satu LP langsung memberi satu sampel. Di n ≥ 200 muncul vertex palsu. PALS hanya sesekali bisa menariknya ke sampel asli; catatan prototipe lama yang menyiratkan PALS cukup di n = 200/500 **tidak** terbukti pada sweep penuh.
- **Kontrol linear:** memori dari 50 citra asli X dan dari 50 "citra hantu" OX berbeda relatif **6.5·10⁻¹⁶** (identik), sedangkan dengan ReLU bedanya 0.71. Lihat `figures/e9_linear_ghosts.png`.

### 2. Batas informasi vs batas algoritma (d = 196, D = 512 → n* = D − d = 316)
Lihat `figures/e9_phase_transition.png`.
- **Teori terkonfirmasi.** σ_min orakel dari [Ĝ_P | V] turun mulus 0.100 → 0.055 (n=200) → 0.0054 (n=300) → **2.8·10⁻¹⁷ di n = 316**, lalu 0 untuk n > 316. Nol di n = 316 berasal dari 2 neuron yang mati di seluruh fase (tiap neuron mati menghapus satu persamaan); tanpa neuron mati, n = 316 masih berpangkat kolom penuh dan baru gagal di 317 (`identifiability_check.py`).
- **Algoritma** (persen = proporsi percobaan yang mendarat di sampel asli; "kupas penuh" = proporsi n yang pulih):

<!-- PHASE_TABLE -->

- **Tidak pernah ada solusi "lolos verifikasi tetapi salah"** di semua percobaan. Di bawah n* ini sesuai teori identifiabilitas. Di atas n*, SLA tidak konvergen ke solusi komplementer apa pun (semua gagal), jadi prediksi "solusi palsu muncul di atas n*" **belum teramati** dengan algoritma ini.
- **Celah informasi–komputasi.** Algoritma lama hanya bekerja sampai n ≈ 50. SLA tanpa prior bekerja sampai sekitar 150–200, dan SLA dengan titik awal citra publik sampai sekitar 250 (13% per percobaan; 0% di 280). Batas informasinya 316.
- **Kupas penuh dengan SLA:**
<!-- PEEL_LINES -->
  - Run kupas penuh lebih besar di Kaggle (`kaggle_out/phase2cap/`, batas sesi 10.5 jam, semuanya terpotong waktu, jadi hanya batas bawah): tanpa prior n = 200 → 0/200 (168 percobaan SLA gagal); awal citra publik n = 250 → 18/250 eksak (0 salah, galat maks 2.6·10⁻¹⁰), n = 280 dan 300 → 0. Jadi di atas n ≈ 200–250 algoritma melambat tajam, padahal secara informasi sampelnya masih tertentu sampai n* = 316.

### 3. ACIL: penyerang memegang dua snapshot memori invers R_{k−1}, R_k
ΔA = R_k⁻¹ − R_{k−1}⁻¹ dihitung lewat Cholesky-solve: ΔA = R_k⁻¹(R_{k−1} − R_k)R_{k−1}⁻¹.
- **(a) Fitur ruang piksel** (dengan bias, D = 4096; basis 30.000 citra kelas 0–4; fase 100 citra kelas 5–9; cond(A₀+γI) = 5.3·10⁶):
  - R disimpan **float64**: galat ΔA 1.9·10⁻⁸ → **99/100 pulih** (galat ≤ 1.6·10⁻⁷).
  - R disimpan **float32**: galat ΔA 8.8·10⁻² → **0/100** dengan Algoritma 1 polos (rank terdeteksi 2085, bukan 100). Versi *whitened* (`whitened_pixels.py`) pada memori yang sama membaca rank tepat 100 → **99/100, nol salah** dalam dua run (galat maks 4.9·10⁻⁷).
- **(b) Setia arsitektur ACIL** (backbone MLP terlatih dibekukan → embedding 64-d ≥ 0 → buffer ReLU(W_feᵀf) **tanpa bias**, W_fe ~ N(0,1), D = 2048, R float64; γ lihat tabel). Yang dipulihkan adalah **embedding**. "Re-identifikasi" berarti tetangga terdekat dari embedding hasil rekonstruksi, di antara **seluruh 60.000** embedding data latih, adalah citra privat yang benar:

<!-- ACIL_EMBED_TABLE -->

  - **Fase kecil (n = 50): 49–50 dari 50 citra latih teridentifikasi ulang** dalam 4–6 menit, baik satu kelas (η = 0.04) maupun lima kelas (η = 0.18).
  - **Fase n = 200 dengan batas 12–15 menit: hanya 3–6 sampel.** Ini dibatasi **waktu**, bukan perlindungan numerik. Buktinya tiga verifikasi tanpa batas waktu ketat berikut.
  - **Verifikasi di laptop** (2 jam, sebelum ada pencatatan per kandidat):
<!-- ACIL_LONG -->
    - Kemajuannya makin cepat karena deflasi mengecilkan n efektif: 25 sampel pertama butuh 35 menit, sedangkan sampel ke-101 sampai 175 hanya 14 menit (`log_acil_embed3_long.txt`).
  - **Verifikasi di Kaggle** (CPU, batas 10 jam; berhenti sendiri setelah 60 kegagalan beruntun; **setiap kandidat dicatat**: benar / duplikat / salah tunjuk, `kaggle_out/acil/`):

<!-- ACIL_KAGGLE -->

  - Di run ini serangan sekitar 5× lebih lambat daripada di laptop (5kelas_n200: 513 menit vs 105 menit), karena setiap run hanya memakai 1 thread dan 4 run berbagi 4 vCPU. Run 1kelas_n200 γ = 10 masih **terpotong batas 10 jam** (sisa rank 65), jadi 97/200 di sana hanya batas bawah. Karena itu dibuat run "hasil maksimal" berikut.
  - **Run "hasil maksimal" di Kaggle** (1 run per sesi dengan 4 thread, checkpoint tiap 15 menit sehingga bisa dilanjutkan ke sesi berikutnya, berhenti setelah **300** kegagalan beruntun; `kaggle_out/acilmax*/`). Kolom "uji rasio" dijelaskan di bawah tabel:

<!-- ACIL_MAX -->

<!-- ACIL_MAX_NOTES -->
  - **Toleransi menentukan hasil: dengan batas tol ≤ 0.05, fase 200 sampel bocor 200/200.** Sapuan batas toleransi pada konfigurasi, backbone, dan seed yang sama (tabel di atas, `kaggle_out/acilmax2/`, `acilmax3/`): tol 0.2 → 141–149 benar dengan sekitar 40 kandidat keliru (salah tunjuk atau duplikat); tol 0.1 → 171–183 benar dengan 13–19 kandidat keliru; tol 0.05 dan 0.02 → **200/200 benar, 0 salah tunjuk, 0 duplikat** pada 1kelas γ = 10, 5kelas γ = 10, dan 1kelas γ = 1. Galat median turun dari 0.1–3.6% ke 1.6·10⁻⁵–7.1·10⁻⁵, hanya 3–11× galat ΔA sendiri, dan run-nya lebih singkat (166–217 menit vs 296–482 menit). Mekanismenya terkonfirmasi: kandidat keliru yang lolos ikut dideflasi (dikurangi ψψᵀ yang bukan suku C), sehingga subruang sisanya tercemar dan kegagalan berantai. Satu nilai tol mengatur tiga hal sekaligus: toleransi komplementaritas SLA, ambang residu span, dan ambang sertifikat PSD. Penyerang bisa memilih batas tanpa kunci jawaban, karena sisa rank di akhir run teramati: turun dari 11–19 (tol 0.2) ke 4–11 (tol 0.1) lalu ke 0–1 (tol ≤ 0.05). Jadi cukup turunkan batas sampai rank habis. Sisa 1 pada γ = 1 adalah satu arah galat pembulatan yang ikut terhitung (rank Weyl 201 > n = 200); run itu menghabiskan 2 detik gagal di arah tersebut setelah sampel ke-200.
  - **Hasilnya tidak bergantung pada pilihan sampel.** Dua tarikan acak lain untuk 200 sampel fase 1 kelas (`1kelas_n200_s2`, `1kelas_n200_s3`; γ = 10, tol 0.02, `kaggle_out/acilmax4/`) juga bocor 200/200 dengan 0 salah tunjuk dan rank habis (galat median 3.1·10⁻⁵ dan 1.6·10⁻⁵, 245 dan 141 menit). Tarikan acak lain untuk fase 5 kelas (`5kelas_n200_s2`, γ = 10, tol 0.02, `kaggle_out/acilmax5/`) juga 200/200, 0 salah tunjuk, rank habis (galat median 1.6·10⁻⁵, 139 menit). Tarikan acak lain untuk 1 kelas γ = 1 (`1kelas_n200_s2`) juga 200/200, 0 salah tunjuk, rank habis (galat median 5.8·10⁻⁵, 198 menit).
  - **Sertifikat PSD tidak ikut menyaring pada fitur tanpa bias.** `pals_hom` memilih skala φ̂ supaya φ̂ᵀC⁺φ̂ = 1, sehingga sertifikatnya selalu pas (rej_cert = 0 di semua run). Penyaring yang benar-benar bekerja hanya konvergensi SLA dan residu span.
<!-- POOLFREE -->
  - **Pengupasan dua tahap (tanpa kumpulan kandidat, `run.py acil_repeel`, `kaggle_out/repeel/`).** Pada tahap 1, kandidat yang keliru ikut dideflasi dan mencemari subruang. Karena itu tahap 2 mulai lagi dari ΔA awal. Kandidat semua run tahap 1 untuk konfigurasi yang sama (embedding identik) digabung, lalu yang residunya < τ = 3·10⁻³ terhadap V₀ dideflasi ulang, mulai dari yang paling yakin. Skalanya dihitung ulang, dan duplikat dilewati bila arah x̂-nya berbeda < 2% dari kandidat yang sudah dipakai. Sisanya dikupas dengan toleransi 0.05, dan proses ini diulang sampai tidak ada kemajuan. Semua langkah ini tidak memakai kunci jawaban maupun kumpulan kandidat; τ dipilih setelah melihat data tahap 1.

<!-- REPEEL -->

  - **Hasil: pengupasan dua tahap tidak menambah hasil pada γ = 0.1.** Keempat putaran berhenti di 114–116 kandidat baru dengan sisa rank 23–25. Hasil akhirnya 68/200 benar dan 50 salah tunjuk (presisi 58%), sama dengan run satu tahap (67–68), dan uji rasio tetap tepat (42/42). Mulai ulang dari ΔA dengan hanya kandidat yang yakin tidak mengubah hasil, jadi pada γ = 0.1 yang membatasi adalah galat pembulatan ΔA (rank Weyl 143 dari 200), bukan cemaran deflasi berantai.

  - **Kesimpulan: klaim privasi ACIL gagal pada setting setianya sendiri.** Memori disimpan sebagai invers R float64 dan penyerang hanya memegang dua snapshot. Meski begitu, pada γ ≥ 1 fase 50 sampel bocor 49–50/50, dan fase 200 sampel bocor **200/200 tanpa satu pun salah tunjuk** begitu batas toleransinya ketat (≤ 0.05): 1kelas γ = 10 dan γ = 1, 5kelas γ = 10. Bila penyerang punya kumpulan kandidat, uji ruang nol pada bagian (c) bahkan menemukan semua anggota fase tanpa LP sama sekali.
  - **γ kecil hanya menghalangi penyerang yang percaya rank Weyl; ini bukan pertahanan.** Setiap kali γ dibagi 10, cond naik 10× (≈ 9·10⁸ → 9·10⁹ → 9·10¹⁰). Pada γ = 0.1, galat ΔA naik ke ~10⁻⁴ dan rank Weyl hanya 116–143 dari 200, sehingga sampel menonjol keluar dari span yang disimpan. Penyerang rank Weyl mendapat 67–68/200 dengan tol 0.2/0.1, malah hanya 36/200 dengan tol 0.02 (45 salah tunjuk; tol ketat menolak sampel yang menonjol keluar span), dan pengupasan dua tahap tetap 68. Uji rasio tetap memberi 42–45 citra dengan presisi 100%. **Penyerang yang tahu n = 200** cukup memakai 200 vektor eigen teratas (`acil_known_n.py`). Pada salinan memori yang dihitung ulang di laptop, dengan galat ΔA 2× lebih besar (rank Weyl 106), ia mendapat **196/200 benar dengan 1 salah tunjuk** (tol 0.01, galat median 0.25%), 190/200 (tol 0.02), dan 182/200 (tol 0.05). Pola toleransinya sama dengan γ ≥ 1: makin ketat makin baik. Pada memori Kaggle yang persis sama dengan tabel di atas (rank Weyl 143), penyerang yang tahu n mendapat **197/200 benar, 2 salah tunjuk** (tol 0.02, galat median 0.11%) dan 193/200 (tol 0.05). **γ lebih kecil tidak menolong:** pada γ = 0.01 (galat ΔA 3.8·10⁻⁴, rank Weyl hanya 89) penyerang yang tahu n tetap mendapat **197/200 benar, 1 salah tunjuk** (tol 0.01, galat median 0.22%), 190/200 (tol 0.02, 4 salah), dan 186/200 (tol 0.05, 8 salah). Pada γ = 0.1 dengan tol lebih ketat: tol 0.005 → **197/200, 1 salah tunjuk** (galat median 0.088%); tol 0.002 → **192/200, 0 salah tunjuk** (galat median 0.075%, 461 menit). Pada γ = 0.001 (galat ΔA 2.0·10⁻³, rank Weyl hanya 37) penyerang yang tahu n masih mendapat **183/200 benar, 6 salah tunjuk** (tol 0.02, galat median 1.3%); tol 0.05 → 176/200 (12 salah); tol 0.01 → 126/200 (4 salah, terpotong batas waktu 11 jam dengan sisa rank 70). Semua hasil (`kaggle_out/acil_knownn/`, `laptop_out/acil_knownn/`):

<!-- ACIL_KNOWNN -->

  - **Variasi antar-run.** Jaringan kecil dilatih ulang di setiap run, dan hasil latihnya tidak identik bit per bit antar-mesin atau antar-jumlah thread. Akibatnya angkanya berbeda-beda: 5kelas_n200 γ = 10 memberi 165/200 di laptop, 153/200 di Kaggle dengan 1 thread, dan 149/200 di Kaggle dengan 4 thread. Pada 1kelas_n200, γ = 1 memberi 121 → 141 dan γ = 0.1 memberi 40 → 67 (rank Weyl 116 → 143). Selisih ini **bukan** dari max_fail 300 (lihat catatan di atas), melainkan dari backbone dan pembulatan numerik yang berbeda. Gambaran besarnya sama.
  - **η = lantai noise / eigenvalue sinyal terlemah** bisa dihitung penyerang sendiri (batas Weyl + Davis–Kahan). Tetapi η adalah batas **terburuk** (arah terlemah), bukan prediktor per sampel. Buktinya, η = 0.18 di 5kelas_n50 tetap memberi 50/50, dan η = 0.12 di 5kelas_n200 memberi 165/200 bila waktunya cukup.
- **(c) Uji keanggotaan lewat ruang nol (penyerang punya kumpulan kandidat).** Skenario re-identifikasi di atas sudah mengasumsikan penyerang memegang kumpulan 60.000 kandidat. Dengan kumpulan itu penyerang tidak perlu LP/SLA sama sekali. Untuk setiap kandidat f cukup dihitung residu ‖(I − V₀V₀ᵀ)φ(f)‖/‖φ(f)‖ terhadap subruang sinyal V₀ dari ΔA, yang setara dengan menguji apakah φ(f) tegak lurus ruang nol ΔA. Anggota fase punya residu setingkat lantai noise, sedangkan bukan anggota tidak. Lihat `figures/e9_acil_membership.png` dan `results_memtest_acil.json` (`memtest.py`, sekitar 4 detik per fase; ΔA dihitung ulang di laptop dari embedding yang sama):

<!-- MEMTEST_ACIL -->

<!-- MEMTEST_ACIL_NOTES -->

### 4. Pertahanan noise (memori klien C + E, E simetris Gaussian; d = 196, D = 512, n = 50)
Lihat `figures/e9_noise_defense.png`.

<!-- NOISE_TABLE -->

- **Tabel di atas memakai batas 400 detik per tingkat.** Di σ = 10⁻⁸, 10⁻⁶ dan 10⁻⁴ batas itu habis, jadi angka bocornya hanya **batas bawah**. Verifikasi tanpa batas waktu ketat di Kaggle CPU (setiap kandidat disimpan). Run pertama (`kaggle_out/noise/`, `noise2/`; batas 3 jam, berhenti setelah 60 gagal beruntun) memakai toleransi min(0.2, 10η). Run ulang (`kaggle_out/noise3/`; batas 5 jam, 150 gagal beruntun) memakai batas toleransi 0.02. **Dengan batas 0.02, semua 50 sampel pulih sampai σ = 10⁻⁴**; angka rendah pada run pertama (1–8/50) adalah artefak toleransi yang sama seperti pada ACIL:
<!-- NOISE_LONG -->
- σ dinyatakan relatif terhadap ‖φ‖² median. Sensitivitas DP Δ = max‖φ‖² = 2.65 × median. Untuk DP (ε = 1, δ = 10⁻⁵) dengan Analyze Gauss (Dwork dkk., STOC 2014) dibutuhkan σ ≈ 4.84Δ ≈ **12.8** dalam satuan ini.
- **Akurasi dihitung dengan γ pilihan pembela** (validasi pada 5.000 data latih terakhir). Dengan γ = 10 tetap, akurasi anjlok ke 23–44% pada σ ≥ 0.1, karena Cfull + E + γI menjadi **tidak definit**. Itu artefak, bukan biaya noise yang sebenarnya.
- **Uji keanggotaan pada memori ber-noise** (uji ruang nol yang sama, kumpulan 60.000 citra latih, `results_memtest_noise.json`, `figures/e9_noise_membership.png`). "Rank Weyl" berarti penyerang menaksir sendiri rank sinyal; "n diketahui" berarti penyerang tahu klien punya 50 sampel. Kolom rekonstruksi memakai angka tanpa batas waktu ketat bila ada; tanda ≥ berarti batas bawah dari run 400 detik:

<!-- MEMTEST_NOISE -->

- **Penyerang yang tahu n** (`noise_known_n.py`): mengupas di subruang top-50 dari C + E, bukan di subruang rank Weyl. Ini relevan di σ = 3·10⁻⁴ dan 10⁻³, tempat rank Weyl (41, 23) lebih kecil dari n. Run Kaggle pertama dibatasi 3 jam; lanjutannya di laptop dengan batas 10 jam dan 300 gagal beruntun (`laptop_out/noise_knownn/`):

<!-- NOISE_KNOWNN -->

- **Jendela toleransi penyerang yang tahu n sempit.** Di σ = 3·10⁻⁴: tol ≤ 0.025 → 0 (semua kandidat ditolak, karena noise lebih besar dari toleransi); tol 0.03–0.04 → 38/50 benar (galat median 7–12%, 2–6 salah tunjuk); tol 0.05, 0.06, 0.08 → hanya 16, 6, 5, semuanya benar tetapi kasar (galat median 9–19%), lalu run berhenti dengan sisa rank 34–45. Kemungkinan besar deflasi dengan kandidat yang kasar mencemari sisa subruang. Di σ = 10⁻³ setiap tol dari 0.05 sampai 0.3 (0.05, 0.07, 0.1, 0.15, 0.2, 0.3) memberi paling banyak 3 benar, tidak satu pun dengan galat < 10%. Jadi σ = 10⁻³ menghentikan kedua penyerang.

<!-- NOISE_WINDOW -->
- Kurva bocor tidak monoton di σ = 10⁻¹⁰ (39/50) vs 10⁻⁸ (45/50 dengan galat < 1%). Penyebabnya aturan toleransi 10η yang terlalu ketat ketika η sangat kecil, sehingga sebagian sampel asli ikut ditolak.
- Serangan **lama** (ambang nol eksak) rapuh: pada D = 4096 sudah gagal di σ = 10⁻¹⁰ (2/50). Disimpan di `results_noise_oldattack_partial.json` sebagai bukti mengapa serangan tahan-noise diperlukan.

### 5. Batasan dan cakupan klaim (wajib ditulis di makalah)
- **Butuh buffer ReLU acak yang diketahui** (G, c / W_fe), seperti keluarga ACIL. **AFL (He dkk., CVPR 2025) tidak memakai buffer acak**: kliennya mengirim Gram dari embedding backbone langsung, sehingga "d" efektifnya adalah dimensi citra dan syarat n + d ≤ D gagal. **Jangan klaim AFL rentan.**
- **Butuh selisih per fase** (dua snapshot R) atau unggahan per klien dengan n ≤ D − d. Satu snapshot akhir yang berisi seluruh data (n ≫ D) **tidak** teridentifikasi.
- **Dua model ancaman, dua serangan.** Tanpa kumpulan kandidat, serangannya adalah rekonstruksi LP/SLA (bagian 1–3), yang juga menghasilkan embedding/citranya. Dengan kumpulan kandidat (skenario re-identifikasi atau keanggotaan), uji ruang nol jauh lebih kuat dan hampir tanpa biaya. Klaim "terlindungi" harus menyebut model ancamannya. Pertahanan noise yang menggagalkan rekonstruksi belum tentu menggagalkan uji keanggotaan (bagian 4).
- Pada ACIL yang dipulihkan adalah **embedding**, bukan citra. Membalik embedding menjadi citra (model inversion) tidak diuji. Re-identifikasi mengasumsikan penyerang punya kumpulan kandidat (skenario *membership/re-identification*).
- Algoritma bersifat heuristik: tidak ada jaminan berhasil sampai n*. Ada celah antara batas komputasi dan batas informasi.
- **Serangan yang gagal karena batas waktu atau setelan bukan bukti data aman.** Angka bocor dari run berbatas waktu hanya batas bawah. Tiga kali kesimpulan awal terbalik setelah diverifikasi tanpa batas ketat: ACIL n = 200 (5/200 → 165/200), noise σ = 10⁻⁶ (13/50 → 50/50), dan ACIL 1kelas γ = 10 (97/200 pada batas 10 jam → 141–171/200). Setelan juga: dengan toleransi longgar (0.08–0.2), ACIL fase 200 hanya 141–149/200 dan noise σ = 3·10⁻⁶–10⁻⁴ hanya 1–8/50; dengan batas 0.02 keduanya menjadi 200/200 dan 50/50. Klaim "terlindungi" hanya ditulis bila serangan berhenti sendiri karena gagal beruntun (atau rank sinyal hilang), bukan karena waktu habis, dan setelah toleransinya diperketat.
- **Bug yang ditemukan dan diperbaiki.** Aturan tanda pada `pals_hom` (fitur tanpa bias) semula memilih ±f berdasarkan "massa positif", yang sama saja dengan lempar koin. Aturan yang benar: Σ_{j∈P} u_j > 0. Hasil ACIL-embed sebelum perbaikan (semua 0 pulih) **tidak sah** dan disimpan sebagai `results_acil_embed2_BUGGY_sign.json`. Hasil `results_acil_embed.json` memakai serangan lama yang juga terdampak.

### 6. Referensi yang sudah diverifikasi
- ACIL: Zhuang dkk., NeurIPS 2022, arXiv 2205.14922 (Pers. 2, 8, 10; kutipan privasi hlm. 4).
- AFL: He dkk., CVPR 2025, arXiv 2405.16240 (Algoritma 1, Pers. 13–15).
- Iurada dkk., "A Law of Data Reconstruction for Random Features (and Beyond)", ICLR 2026, arXiv 2509.22214. Penyerangnya melihat θ*; syarat p ≫ d·n; hasilnya aproksimasi.
- O. L. Mangasarian, "Solution of General Linear Complementarity Problems via Nondifferentiable Concave Minimization", *Acta Mathematica Vietnamica* 22(1), 1997 (tech report UW-Madison 96-10). SLA berhenti dalam jumlah langkah hingga.
- C. Dwork, K. Talwar, A. Thakurta, L. Zhang, "Analyze Gauss: Optimal Bounds for Privacy-Preserving Principal Component Analysis", STOC 2014, hlm. 11–20.
