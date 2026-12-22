# E9 — Kebocoran data latih dari memori autokorelasi (`eksperimen/e9_memory_leak/`)

Catatan hasil lengkap eksperimen makalah (bahasa Indonesia). Semua angka dibangkitkan dari berkas `results_*.json` oleh `fill_readme.py`. Jalur `e9_memory_leak/...` relatif terhadap folder `eksperimen/`; `kaggle_out/`, `laptop_out/` dan `kaggle/` ada di dalam `e9_memory_leak/`.


## Latar
Metode *analytic learning*, misalnya ACIL (Zhuang dkk., NeurIPS 2022, arXiv 2205.14922) dan AFL (He dkk., CVPR 2025, arXiv 2405.16240), tidak menyimpan data latih lama. Sebagai gantinya mereka menyimpan atau mengirim **matriks autokorelasi**:
- ACIL menyimpan R_k = (Σ X_iᵀX_i + γI)⁻¹ (Pers. 8), dengan fitur X = ReLU(X_cnn·W_fe), W_fe acak normal, ReLU, tanpa bias, d_fe = 8000 untuk CIFAR-100 (Pers. 2).
- AFL: setiap klien mengirim C_k = X_kᵀX_k + γI ke server (Algoritma 1, Pers. 13–15). Catatan: X_k di AFL adalah embedding backbone **langsung, tanpa buffer ReLU acak**, sehingga AFL berada di luar cakupan serangan ini (lihat "Batasan").

Klaim ACIL, dikutip apa adanya (hlm. 4): *"it is impossible to reverse-engineer the process to obtain the original samples based on the R_k only, avoiding possible breaching of data privacy."*

## Teori (semua materi IF2123)
Model fitur φ(x) = ReLU(Gᵀx + c), memori C = ΦᵀΦ = Σ φ_iφ_iᵀ.

1. **Fitur linear → mustahil (simetri rotasi).** Bila φ(x) = Gᵀx, maka C(X) = C(OX) untuk setiap matriks ortogonal O, karena GᵀXᵀOᵀOXG = GᵀXᵀXG. Data hanya teridentifikasi sampai rotasi. Klaim privasi *benar* untuk kasus linear.
2. **Span dan sertifikat.** range(C) = span{φ_i}. Bila Φ full row rank, matriks hat H = I_n, sehingga φ_iᵀC⁺φ_i = 1 dan C − φ_iφ_iᵀ ⪰ 0 dengan rank n−1. Akibatnya sampel bisa "dikupas" satu per satu secara eksak (deflasi rank-1).
3. **ReLU memecah simetri: sampel adalah extreme ray kerucut polihedral.** Dengan φ_i = Vα_i (V basis eigen C):
   - φ_i ≥ 0 dan bernilai nol tepat di Z_i (sekitar separuh koordinat).
   - Jadi α_i ∈ K = {α : Vα ≥ 0} dan memenuhi |Z_i| ≫ n−1 kendala secara tepat (aktif).
   - Akibatnya α_i adalah extreme ray K bila rank(V_{Z_i}) = n−1. Syarat perlunya |Z_i| ≥ n−1.
   - Ray ini dicari sebagai **vertex LP**, lalu dimurnikan dengan **null space** V_{Z_i} (SVD).
4. **Pemulihan citra = SPL.** Pada neuron aktif P, berlaku G_Pᵀx = φ_P − c_P: sistem |P|×d yang overdetermined dan konsisten, diselesaikan dengan least squares. Hasilnya unik bila |P| ≥ d.
5. **Ambang identifiabilitas (hitung dimensi).** Pasangan (x_i, α_i) menyelesaikan SPL [Ĝ_P | −V]·[x; α] = −ĉ_P (D persamaan, d+n peubah).
   - Unik ⇔ matriks itu full column rank, sehingga perlu **n ≤ D − d**.
   - Bandingkan dengan Iurada dkk. (ICLR 2026, arXiv 2509.22214): penyerangnya hanya melihat satu vektor bobot θ*, dengan syarat p ≫ d·n dan hasil aproksimasi.
   - Di sini penyerang melihat seluruh span (memori), sehingga syaratnya *penjumlahan* n + d ≤ D dan hasilnya **eksak**.
6. **PALS** (pattern-alternating least squares) dipakai bila vertex LP palsu. Caranya: tebak pola aktif → selesaikan min‖(I−VVᵀ)(Ĝ_Px+ĉ_P)‖ (SPL d×d) → perbarui pola → ulangi.
7. **ReLU = komplementaritas linear (LCP).** Untuk w = Vα dan u = Gᵀx + c, berlaku
   w ≥ 0,  s := w − u ≥ 0,  wᵀs = 0  ⇔  w = ReLU(u).
   Buktinya per koordinat: bila w_j = 0 maka u_j ≤ 0; bila w_j > 0 maka s_j = 0, jadi w_j = u_j.
   - Akibatnya **sampel privat = solusi komplementer** dari polihedron Q = {(α, x) : Vα ≥ 0, Vα − Gᵀx ≥ c}.
   - Solusi trivial α = 0 butuh {x : Gᵀx + c ≤ 0} feasible. Untuk G acak dan D ≫ d ini tidak feasible (dicek dengan LP: *infeasible*).
   - Pencarinya **SLA Mangasarian**: minimalkan fungsi cekung Σ_j min(w_j, s_j) di Q dengan linearisasi berurutan, sehingga setiap langkah adalah **satu LP**. SLA berhenti dalam jumlah langkah hingga di titik stasioner (O. L. Mangasarian, *Acta Math. Vietnamica* 22(1), 1997; tech report UW-Madison 96-10).
   - Hasil SLA lalu dipoles dengan PALS (least squares pada pola yang sudah benar) supaya presisinya penuh.
8. **Rank di bawah noise (batas Weyl) dan toleransi (Davis–Kahan).**
   - Bila penyerang melihat C + E dengan C ⪰ 0, maka λ_min(C+E) ≥ −‖E‖. Jadi |λ_min| adalah estimasi lantai noise yang bisa dihitung penyerang, dan rank = jumlah eigenvalue > 3|λ_min|.
   - Sudut subruang ≈ ‖E‖/λ_sinyal-terkecil (Davis–Kahan), sehingga toleransi verifikasi diset 10η dengan η = lantai/λ_sinyal-terkecil.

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

  | n | σ_min orakel | LP+PALS (kupas penuh) | SLA tanpa prior (per percobaan) | SLA awal citra publik (per percobaan) |
  |---|---|---|---|---|
  | 50 | 0.0999 | 50/50 | 15/15 asli, 0 salah (2 s/perc.) | – |
  | 100 | 0.0909 | 0/100 | 13/15 asli, 0 salah (12 s/perc.) | 15/15 asli, 0 salah (3 s/perc.) |
  | 150 | 0.0728 | 0/150 | 7/15 asli, 0 salah (47 s/perc.) | – |
  | 200 | 0.0547 | 0/200 | 0/15 asli, 0 salah (49 s/perc.) | 7/15 asli, 0 salah (21 s/perc.) |
  | 250 | 0.0309 | 0/250 | – | 2/15 asli, 0 salah (65 s/perc.) |
  | 280 | 0.0153 | 0/280 | – | 0/15 asli, 0 salah (192 s/perc.) |
  | 300 | 0.0054 | 0/300 | – | – |
  | 316 | 2.76e-17 | 0/316 | – | – |
  | 330 | 0 | 0/330 | 0/10 asli, 0 salah (253 s/perc.) | 0/10 asli, 0 salah (98 s/perc.) |
  | 360 | 0 | 0/360 | – | 0/10 asli, 0 salah (26 s/perc.) |
  | 400 | 0 | 0/400 | – | – |
  | 450 | 0 | 0/450 | – | – |

- **Tidak pernah ada solusi "lolos verifikasi tetapi salah"** di semua percobaan. Di bawah n* ini sesuai teori identifiabilitas. Di atas n*, SLA tidak konvergen ke solusi komplementer apa pun (semua gagal), jadi prediksi "solusi palsu muncul di atas n*" **belum teramati** dengan algoritma ini.
- **Celah informasi–komputasi.** Algoritma lama hanya bekerja sampai n ≈ 50. SLA tanpa prior bekerja sampai sekitar 150–200, dan SLA dengan titik awal citra publik sampai sekitar 250 (13% per percobaan; 0% di 280). Batas informasinya 316.
- **Kupas penuh dengan SLA:**
  - tanpa prior, n = 100: **100/100 pulih eksak**, 0 salah, galat maks 7.8·10⁻¹⁰, waktu 20 menit (53 lewat SLA, 47 lewat LP setelah deflasi mengecilkan n). Algoritma lama: 0/100.
  - awal citra publik, n = 200: **200/200 pulih eksak**, 0 salah, galat maks 3.4·10⁻⁹, waktu 52 menit (159 lewat SLA, 41 lewat LP setelah deflasi mengecilkan n). Algoritma lama: 0/200.
  - Run kupas penuh lebih besar di Kaggle (`kaggle_out/phase2cap/`, batas sesi 10.5 jam, semuanya terpotong waktu, jadi hanya batas bawah): tanpa prior n = 200 → 0/200 (168 percobaan SLA gagal); awal citra publik n = 250 → 18/250 eksak (0 salah, galat maks 2.6·10⁻¹⁰), n = 280 dan 300 → 0. Jadi di atas n ≈ 200–250 algoritma melambat tajam, padahal secara informasi sampelnya masih tertentu sampai n* = 316.

### 3. ACIL: penyerang memegang dua snapshot memori invers R_{k−1}, R_k
ΔA = R_k⁻¹ − R_{k−1}⁻¹ dihitung lewat Cholesky-solve: ΔA = R_k⁻¹(R_{k−1} − R_k)R_{k−1}⁻¹.
- **(a) Fitur ruang piksel** (dengan bias, D = 4096; basis 30.000 citra kelas 0–4; fase 100 citra kelas 5–9; cond(A₀+γI) = 5.3·10⁶):
  - R disimpan **float64**: galat ΔA 1.9·10⁻⁸ → **99/100 pulih** (galat ≤ 1.6·10⁻⁷).
  - R disimpan **float32**: galat ΔA 8.8·10⁻² → **0/100** dengan Algoritma 1 polos (rank terdeteksi 2085, bukan 100). Versi *whitened* (`whitened_pixels.py`) pada memori yang sama membaca rank tepat 100 → **99/100, nol salah** dalam dua run (galat maks 4.9·10⁻⁷).
- **(b) Setia arsitektur ACIL** (backbone MLP terlatih dibekukan → embedding 64-d ≥ 0 → buffer ReLU(W_feᵀf) **tanpa bias**, W_fe ~ N(0,1), D = 2048, R float64; γ lihat tabel). Yang dipulihkan adalah **embedding**. "Re-identifikasi" berarti tetangga terdekat dari embedding hasil rekonstruksi, di antara **seluruh 60.000** embedding data latih, adalah citra privat yang benar:

  | fase | n | γ | λ_min/λ_max ΔA | galat ΔA | η | bocor < 1% | bocor < 10% | re-identifikasi | waktu (batas 12–15 menit) |
  |---|---|---|---|---|---|---|---|---|---|
  | 1kelas_n50 | 50 | 10 | 2.7·10⁻⁵ | 1.6·10⁻⁵ | 0.037 | 43 | 48 | **49/50** | 330 s |
  | 5kelas_n200 | 200 | 10 | 3.0·10⁻⁷ | 2.7·10⁻⁶ | 0.12 | 5 | 5 | **5/200** | 749 s |
  | 5kelas_n50 | 50 | 10 | 6.6·10⁻⁶ | 4.8·10⁻⁶ | 0.18 | 50 | 50 | **50/50** | 227 s |
  | 1kelas_n200 | 200 | 10 | 8.0·10⁻⁷ | 3.2·10⁻⁶ | 0.16 | 3 | 3 | **3/200** | 904 s |
  | 1kelas_n200 | 200 | 1 | 8.0·10⁻⁷ | 2.1·10⁻⁵ | 0.33 | 3 | 3 | **4/200** | 933 s |
  | 1kelas_n200 | 200 | 0.1 | 8.0·10⁻⁷ | 1.8·10⁻⁴ | 0.33 | 1 | 6 | **6/200** | 915 s |

  - **Fase kecil (n = 50): 49–50 dari 50 citra latih teridentifikasi ulang** dalam 4–6 menit, baik satu kelas (η = 0.04) maupun lima kelas (η = 0.18).
  - **Fase n = 200 dengan batas 12–15 menit: hanya 3–6 sampel.** Ini dibatasi **waktu**, bukan perlindungan numerik. Buktinya tiga verifikasi tanpa batas waktu ketat berikut.
  - **Verifikasi di laptop** (2 jam, sebelum ada pencatatan per kandidat):
    - **5kelas_n200, γ = 10, batas 120 menit: 165/200 citra latih teridentifikasi ulang** di antara 60.000 kandidat; 103 dengan galat embedding < 1% dan 164 < 10% (median 7.5·10⁻³). Waktu 105 menit di CPU laptop.
    - Serangan berhenti sendiri setelah 60 kegagalan beruntun dengan sisa rank 8. Sebelumnya tidak ada satu pun penolakan. Dari 192 kandidat yang lolos verifikasi, 165 menunjuk sampel fase yang berbeda; sisanya (27) adalah duplikat atau salah cocok (tidak dipisahkan di log). Jadi presisi ≥ 85.9%.
    - Kemajuannya makin cepat karena deflasi mengecilkan n efektif: 25 sampel pertama butuh 35 menit, sedangkan sampel ke-101 sampai 175 hanya 14 menit (`log_acil_embed3_long.txt`).
  - **Verifikasi di Kaggle** (CPU, batas 10 jam; berhenti sendiri setelah 60 kegagalan beruntun; **setiap kandidat dicatat**: benar / duplikat / salah tunjuk, `kaggle_out/acil/`):

  | fase | γ | cond | rank Weyl | η | kandidat | **benar (re-id)** | salah tunjuk | duplikat | presisi | < 1% | < 10% | median galat | berhenti | waktu |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 5kelas_n200 | 10 | 8.8·10⁸ | 200/200 | 0.11 | 188 | **153/200** | 35 | 0 | 81% | 100 | 153 | 0.8% | gagal beruntun | 513 mnt |
  | 1kelas_n200 | 10 | 8.8·10⁸ | 200/200 | 0.10 | 135 | **97/200** | 35 | 3 | 72% | 14 | 89 | 5.5% | batas waktu | 601 mnt |
  | 1kelas_n200 | 1 | 8.8·10⁹ | 199/200 | 0.31 | 178 | **121/200** | 57 | 0 | 68% | 17 | 110 | 6.0% | gagal beruntun | 597 mnt |
  | 1kelas_n200 | 0.1 | 8.8·10¹⁰ | 116/200 | 0.33 | 92 | **40/200** | 52 | 0 | 43% | 3 | 21 | 28.4% | gagal beruntun | 154 mnt |

  - Di run ini serangan sekitar 5× lebih lambat daripada di laptop (5kelas_n200: 513 menit vs 105 menit), karena setiap run hanya memakai 1 thread dan 4 run berbagi 4 vCPU. Run 1kelas_n200 γ = 10 masih **terpotong batas 10 jam** (sisa rank 65), jadi 97/200 di sana hanya batas bawah. Karena itu dibuat run "hasil maksimal" berikut.
  - **Run "hasil maksimal" di Kaggle** (1 run per sesi dengan 4 thread, checkpoint tiap 15 menit sehingga bisa dilanjutkan ke sesi berikutnya, berhenti setelah **300** kegagalan beruntun; `kaggle_out/acilmax*/`). Kolom "uji rasio" dijelaskan di bawah tabel:

  | fase | γ | tol | rank Weyl | η | kandidat | **benar (re-id)** | salah tunjuk | duplikat | presisi | **uji rasio d₁/d₂ < 0.5: benar/diterima** | < 1% | < 10% | median galat | berhenti | waktu |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 5kelas_n200 | 10 | 0.2 | 200/200 | 0.06 | 189 | **149/200** | 40 | 0 | 78.8% | **134/134** | 97 | 149 | 0.9% | gagal beruntun (sisa rank 11) | 347 mnt |
  | 5kelas_n200 | 10 | 0.1 | 200/200 | 0.06 | 196 | **183/200** | 13 | 0 | 93.4% | **171/171** | 154 | 187 | 0.1% | gagal beruntun (sisa rank 4) | 318 mnt |
  | 5kelas_n200 | 10 | 0.02 | 200/200 | 0.06 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 1.6·10⁻⁵ | selesai (rank habis) | 166 mnt |
  | 1kelas_n200 | 10 | 0.2 | 200/200 | 0.07 | 181 | **141/200** | 39 | 1 | 77.9% | **120/121** (1 duplikat) | 33 | 131 | 3.6% | gagal beruntun (sisa rank 19) | 482 mnt |
  | 1kelas_n200 | 10 | 0.1 | 200/200 | 0.07 | 189 | **171/200** | 18 | 0 | 90.5% | **148/148** | 71 | 165 | 1.6% | gagal beruntun (sisa rank 11) | 393 mnt |
  | 1kelas_n200 | 10 | 0.05 | 200/200 | 0.07 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 2.0·10⁻⁵ | selesai (rank habis) | 217 mnt |
  | 1kelas_n200 | 10 | 0.02 | 200/200 | 0.07 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 1.8·10⁻⁵ | selesai (rank habis) | 169 mnt |
  | 1kelas_n200_s2 | 10 | 0.02 | 200/200 | 0.14 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 3.1·10⁻⁵ | selesai (rank habis) | 245 mnt |
  | 1kelas_n200_s3 | 10 | 0.02 | 200/200 | 0.09 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 1.6·10⁻⁵ | selesai (rank habis) | 141 mnt |
  | 1kelas_n400 | 10 | 0.02 | 400/400 | 0.33 | 41 | **41/400** | 0 | 0 | 100.0% | **41/41** | 41 | 41 | 2.5·10⁻⁵ | batas waktu sesi (bisa dilanjutkan) (sisa rank 359) | 651 mnt |
  | 5kelas_n200_s2 | 10 | 0.02 | 200/200 | 0.12 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 1.6·10⁻⁵ | selesai (rank habis) | 139 mnt |
  | 1kelas_n200 | 1 | 0.2 | 201/200 | 0.33 | 183 | **141/200** | 42 | 0 | 77.0% | **119/119** | 50 | 126 | 3.0% | gagal beruntun (sisa rank 18) | 440 mnt |
  | 1kelas_n200 | 1 | 0.1 | 201/200 | 0.33 | 195 | **176/200** | 18 | 1 | 90.3% | **164/165** (1 duplikat) | 96 | 171 | 1.1% | gagal beruntun (sisa rank 6) | 296 mnt |
  | 1kelas_n200 | 1 | 0.02 | 201/200 | 0.33 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 7.1·10⁻⁵ | gagal beruntun (sisa rank 1) | 180 mnt |
  | 1kelas_n200_s2 | 1 | 0.02 | 200/200 | 0.23 | 200 | **200/200** | 0 | 0 | 100.0% | **200/200** | 200 | 200 | 5.8·10⁻⁵ | selesai (rank habis) | 198 mnt |
  | 1kelas_n200 | 0.1 | 0.2 | 143/200 | 0.33 | 121 | **67/200** | 53 | 1 | 55.4% | **45/45** | 5 | 46 | 17.8% | gagal beruntun (sisa rank 22) | 206 mnt |
  | 1kelas_n200 | 0.1 | 0.1 | 143/200 | 0.33 | 121 | **68/200** | 53 | 0 | 56.2% | **47/47** | 6 | 47 | 15.8% | gagal beruntun (sisa rank 22) | 185 mnt |
  | 1kelas_n200 | 0.1 | 0.02 | 143/200 | 0.33 | 81 | **36/200** | 45 | 0 | 44.4% | **24/24** | 8 | 25 | 24.8% | gagal beruntun (sisa rank 62) | 570 mnt |

  - **Semua 17 dari 18 run berhenti sendiri** (gagal beruntun, selesai (rank habis)) dalam satu sesi (2.3–9.5 jam). Jadi angka ini batas algoritmanya, bukan batas waktu.
  - **max_fail 300 tidak menambah apa pun dibanding 60.** Di setiap run, penolakan sebelum rentetan gagal terakhir hanya 0–322 kali, tidak pernah 60 beruntun. Run-nya deterministik (seed tetap), jadi dengan batas 60 run akan berhenti di titik yang persis sama. Ini menguatkan bahwa "gagal beruntun" memang tembok sungguhan, bukan nasib buruk.
  - **Uji rasio: penyerang bisa menyaring sendiri.** Untuk setiap kandidat, penyerang menghitung d₁/d₂, yaitu jarak ke tetangga terdekat dibagi jarak ke tetangga kedua di kumpulan 60.000 kandidat, tanpa kunci jawaban. Rasio ini memisahkan kandidat benar dari yang tidak dengan AUC 0.93–1.00. Dengan aturan d₁/d₂ < 0.5, **salah tunjuk total di 18 run = 0**, dan 24–200 citra latih per run teridentifikasi ulang tanpa salah tunjuk. Yang lolos selain itu hanya 2 duplikat, dan duplikat mudah dikenali karena menunjuk citra yang sama dengan kandidat lain. Catatan jujur: ambang 0.5 dipilih setelah melihat data. Pada ambang 0.8 masih ada 0–4 salah tunjuk per run.
  - **Toleransi menentukan hasil: dengan batas tol ≤ 0.05, fase 200 sampel bocor 200/200.** Sapuan batas toleransi pada konfigurasi, backbone, dan seed yang sama (tabel di atas, `kaggle_out/acilmax2/`, `acilmax3/`): tol 0.2 → 141–149 benar dengan sekitar 40 kandidat keliru (salah tunjuk atau duplikat); tol 0.1 → 171–183 benar dengan 13–19 kandidat keliru; tol 0.05 dan 0.02 → **200/200 benar, 0 salah tunjuk, 0 duplikat** pada 1kelas γ = 10, 5kelas γ = 10, dan 1kelas γ = 1. Galat median turun dari 0.1–3.6% ke 1.6·10⁻⁵–7.1·10⁻⁵, hanya 3–11× galat ΔA sendiri, dan run-nya lebih singkat (166–217 menit vs 296–482 menit). Mekanismenya terkonfirmasi: kandidat keliru yang lolos ikut dideflasi (dikurangi ψψᵀ yang bukan suku C), sehingga subruang sisanya tercemar dan kegagalan berantai. Satu nilai tol mengatur tiga hal sekaligus: toleransi komplementaritas SLA, ambang residu span, dan ambang sertifikat PSD. Penyerang bisa memilih batas tanpa kunci jawaban, karena sisa rank di akhir run teramati: turun dari 11–19 (tol 0.2) ke 4–11 (tol 0.1) lalu ke 0–1 (tol ≤ 0.05). Jadi cukup turunkan batas sampai rank habis. Sisa 1 pada γ = 1 adalah satu arah galat pembulatan yang ikut terhitung (rank Weyl 201 > n = 200); run itu menghabiskan 2 detik gagal di arah tersebut setelah sampel ke-200.
  - **Hasilnya tidak bergantung pada pilihan sampel.** Dua tarikan acak lain untuk 200 sampel fase 1 kelas (`1kelas_n200_s2`, `1kelas_n200_s3`; γ = 10, tol 0.02, `kaggle_out/acilmax4/`) juga bocor 200/200 dengan 0 salah tunjuk dan rank habis (galat median 3.1·10⁻⁵ dan 1.6·10⁻⁵, 245 dan 141 menit). Tarikan acak lain untuk fase 5 kelas (`5kelas_n200_s2`, γ = 10, tol 0.02, `kaggle_out/acilmax5/`) juga 200/200, 0 salah tunjuk, rank habis (galat median 1.6·10⁻⁵, 139 menit). Tarikan acak lain untuk 1 kelas γ = 1 (`1kelas_n200_s2`) juga 200/200, 0 salah tunjuk, rank habis (galat median 5.8·10⁻⁵, 198 menit).
  - **Sertifikat PSD tidak ikut menyaring pada fitur tanpa bias.** `pals_hom` memilih skala φ̂ supaya φ̂ᵀC⁺φ̂ = 1, sehingga sertifikatnya selalu pas (rej_cert = 0 di semua run). Penyaring yang benar-benar bekerja hanya konvergensi SLA dan residu span.
  - **Skor keyakinan tanpa kumpulan kandidat.** Residu span φ(x̂) terhadap subruang sinyal awal V₀ bisa dihitung penyerang sendiri. Skor ini memisahkan kandidat benar dari yang tidak dengan AUC 0.89–0.96 pada γ ≥ 1 (0.76 pada γ < 1). Dengan ambang residu < 10⁻³, yang lolos 15–75 kandidat per run pada γ ≥ 1 tanpa satu pun salah tunjuk atau duplikat di semua run. Ambang ini juga dipilih setelah melihat data, dan cakupannya lebih kecil daripada uji rasio yang memakai kumpulan kandidat.
  - **Pengupasan dua tahap (tanpa kumpulan kandidat, `run.py acil_repeel`, `kaggle_out/repeel/`).** Pada tahap 1, kandidat yang keliru ikut dideflasi dan mencemari subruang. Karena itu tahap 2 mulai lagi dari ΔA awal. Kandidat semua run tahap 1 untuk konfigurasi yang sama (embedding identik) digabung, lalu yang residunya < τ = 3·10⁻³ terhadap V₀ dideflasi ulang, mulai dari yang paling yakin. Skalanya dihitung ulang, dan duplikat dilewati bila arah x̂-nya berbeda < 2% dari kandidat yang sudah dipakai. Sisanya dikupas dengan toleransi 0.05, dan proses ini diulang sampai tidak ada kemajuan. Semua langkah ini tidak memakai kunci jawaban maupun kumpulan kandidat; τ dipilih setelah melihat data tahap 1.

  | fase | γ | kandidat tahap 1 | putaran | yakin, dideflasi ulang (putaran akhir) | kandidat baru (putaran akhir) | **benar (re-id)** | salah tunjuk | duplikat | presisi | uji rasio d₁/d₂ < 0.5 | < 1% | < 10% | sisa rank | waktu |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1kelas_n200 | 0.1 | 242 dari 2 run | 4 | 4 | 114 | **68/200** | 50 | 0 | 57.6% | 42/42 | 8 | 44 | 25 | 530 mnt |

  - **Hasil: pengupasan dua tahap tidak menambah hasil pada γ = 0.1.** Keempat putaran berhenti di 114–116 kandidat baru dengan sisa rank 23–25. Hasil akhirnya 68/200 benar dan 50 salah tunjuk (presisi 58%), sama dengan run satu tahap (67–68), dan uji rasio tetap tepat (42/42). Mulai ulang dari ΔA dengan hanya kandidat yang yakin tidak mengubah hasil, jadi pada γ = 0.1 yang membatasi adalah galat pembulatan ΔA (rank Weyl 143 dari 200), bukan cemaran deflasi berantai.

  - **Kesimpulan: klaim privasi ACIL gagal pada setting setianya sendiri.** Memori disimpan sebagai invers R float64 dan penyerang hanya memegang dua snapshot. Meski begitu, pada γ ≥ 1 fase 50 sampel bocor 49–50/50, dan fase 200 sampel bocor **200/200 tanpa satu pun salah tunjuk** begitu batas toleransinya ketat (≤ 0.05): 1kelas γ = 10 dan γ = 1, 5kelas γ = 10. Bila penyerang punya kumpulan kandidat, uji ruang nol pada bagian (c) bahkan menemukan semua anggota fase tanpa LP sama sekali.
  - **γ kecil hanya menghalangi penyerang yang percaya rank Weyl; ini bukan pertahanan.** Setiap kali γ dibagi 10, cond naik 10× (≈ 9·10⁸ → 9·10⁹ → 9·10¹⁰). Pada γ = 0.1, galat ΔA naik ke ~10⁻⁴ dan rank Weyl hanya 116–143 dari 200, sehingga sampel menonjol keluar dari span yang disimpan. Penyerang rank Weyl mendapat 67–68/200 dengan tol 0.2/0.1, malah hanya 36/200 dengan tol 0.02 (45 salah tunjuk; tol ketat menolak sampel yang menonjol keluar span), dan pengupasan dua tahap tetap 68. Uji rasio tetap memberi 42–45 citra dengan presisi 100%. **Penyerang yang tahu n = 200** cukup memakai 200 vektor eigen teratas (`acil_known_n.py`). Pada salinan memori yang dihitung ulang di laptop, dengan galat ΔA 2× lebih besar (rank Weyl 106), ia mendapat **196/200 benar dengan 1 salah tunjuk** (tol 0.01, galat median 0.25%), 190/200 (tol 0.02), dan 182/200 (tol 0.05). Pola toleransinya sama dengan γ ≥ 1: makin ketat makin baik. Pada memori Kaggle yang persis sama dengan tabel di atas (rank Weyl 143), penyerang yang tahu n mendapat **197/200 benar, 2 salah tunjuk** (tol 0.02, galat median 0.11%) dan 193/200 (tol 0.05). **γ lebih kecil tidak menolong:** pada γ = 0.01 (galat ΔA 3.8·10⁻⁴, rank Weyl hanya 89) penyerang yang tahu n tetap mendapat **197/200 benar, 1 salah tunjuk** (tol 0.01, galat median 0.22%), 190/200 (tol 0.02, 4 salah), dan 186/200 (tol 0.05, 8 salah). Pada γ = 0.1 dengan tol lebih ketat: tol 0.005 → **197/200, 1 salah tunjuk** (galat median 0.088%); tol 0.002 → **192/200, 0 salah tunjuk** (galat median 0.075%, 461 menit). Pada γ = 0.001 (galat ΔA 2.0·10⁻³, rank Weyl hanya 37) penyerang yang tahu n masih mendapat **183/200 benar, 6 salah tunjuk** (tol 0.02, galat median 1.3%); tol 0.05 → 176/200 (12 salah); tol 0.01 → 126/200 (4 salah, terpotong batas waktu 11 jam dengan sisa rank 70). Semua hasil (`kaggle_out/acil_knownn/`, `laptop_out/acil_knownn/`):

  | tempat | γ | rank dipakai | rank Weyl | galat ΔA | tol | diterima | **benar (re-id)** | salah tunjuk / duplikat | < 1% | < 10% | median galat | sisa rank | berhenti | waktu |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Kaggle (memori = run di atas) | 0.1 | 200 (tahu n) | 143 | 7.5·10⁻⁵ | 0.002 | 192 | **192/200** | 0 / 0 | 187 | 192 | 0.075% | 8 | gagal beruntun | 461 mnt |
  | Kaggle (memori = run di atas) | 0.1 | 200 (tahu n) | 143 | 7.5·10⁻⁵ | 0.005 | 198 | **197/200** | 1 / 0 | 189 | 197 | 0.088% | 2 | gagal beruntun | 164 mnt |
  | Kaggle (memori = run di atas) | 0.1 | 200 (tahu n) | 143 | 7.5·10⁻⁵ | 0.02 | 199 | **197/200** | 2 / 0 | 181 | 197 | 0.11% | 1 | gagal beruntun | 195 mnt |
  | Kaggle (memori = run di atas) | 0.1 | 200 (tahu n) | 143 | 7.5·10⁻⁵ | 0.05 | 197 | **193/200** | 4 / 0 | 142 | 192 | 0.4% | 3 | gagal beruntun | 289 mnt |
  | Kaggle (memori = run di atas) | 0.01 | 200 (tahu n) | 89 | 3.8·10⁻⁴ | 0.01 | 198 | **197/200** | 1 / 0 | 178 | 197 | 0.22% | 2 | gagal beruntun | 243 mnt |
  | Kaggle (memori = run di atas) | 0.01 | 200 (tahu n) | 89 | 3.8·10⁻⁴ | 0.02 | 194 | **190/200** | 4 / 0 | 149 | 187 | 0.36% | 6 | gagal beruntun | 265 mnt |
  | Kaggle (memori = run di atas) | 0.01 | 200 (tahu n) | 89 | 3.8·10⁻⁴ | 0.05 | 195 | **186/200** | 8 / 1 | 115 | 184 | 0.74% | 5 | gagal beruntun | 307 mnt |
  | Kaggle (memori = run di atas) | 0.001 | 200 (tahu n) | 37 | 2.0·10⁻³ | 0.01 | 130 | **126/200** | 4 / 0 | 62 | 126 | 1% | 70 | batas waktu | 660 mnt |
  | Kaggle (memori = run di atas) | 0.001 | 200 (tahu n) | 37 | 2.0·10⁻³ | 0.02 | 190 | **183/200** | 6 / 1 | 75 | 182 | 1.3% | 10 | gagal beruntun | 270 mnt |
  | Kaggle (memori = run di atas) | 0.001 | 200 (tahu n) | 37 | 2.0·10⁻³ | 0.05 | 188 | **176/200** | 12 / 0 | 41 | 167 | 2.4% | 12 | gagal beruntun | 301 mnt |
  | laptop (ΔA dihitung ulang) | 0.1 | 200 (tahu n) | 106 | 1.5·10⁻⁴ | 0.01 | 197 | **196/200** | 1 / 0 | 172 | 195 | 0.25% | 3 | gagal beruntun | 145 mnt |
  | laptop (ΔA dihitung ulang) | 0.1 | 200 (tahu n) | 106 | 1.5·10⁻⁴ | 0.02 | 196 | **190/200** | 6 / 0 | 131 | 188 | 0.59% | 4 | gagal beruntun | 157 mnt |
  | laptop (ΔA dihitung ulang) | 0.1 | 200 (tahu n) | 106 | 1.5·10⁻⁴ | 0.05 | 195 | **182/200** | 13 / 0 | 132 | 181 | 0.55% | 5 | gagal beruntun | 188 mnt |

  - **Variasi antar-run.** Jaringan kecil dilatih ulang di setiap run, dan hasil latihnya tidak identik bit per bit antar-mesin atau antar-jumlah thread. Akibatnya angkanya berbeda-beda: 5kelas_n200 γ = 10 memberi 165/200 di laptop, 153/200 di Kaggle dengan 1 thread, dan 149/200 di Kaggle dengan 4 thread. Pada 1kelas_n200, γ = 1 memberi 121 → 141 dan γ = 0.1 memberi 40 → 67 (rank Weyl 116 → 143). Selisih ini **bukan** dari max_fail 300 (lihat catatan di atas), melainkan dari backbone dan pembulatan numerik yang berbeda. Gambaran besarnya sama.
  - **η = lantai noise / eigenvalue sinyal terlemah** bisa dihitung penyerang sendiri (batas Weyl + Davis–Kahan). Tetapi η adalah batas **terburuk** (arah terlemah), bukan prediktor per sampel. Buktinya, η = 0.18 di 5kelas_n50 tetap memberi 50/50, dan η = 0.12 di 5kelas_n200 memberi 165/200 bila waktunya cukup.
- **(c) Uji keanggotaan lewat ruang nol (penyerang punya kumpulan kandidat).** Skenario re-identifikasi di atas sudah mengasumsikan penyerang memegang kumpulan 60.000 kandidat. Dengan kumpulan itu penyerang tidak perlu LP/SLA sama sekali. Untuk setiap kandidat f cukup dihitung residu ‖(I − V₀V₀ᵀ)φ(f)‖/‖φ(f)‖ terhadap subruang sinyal V₀ dari ΔA, yang setara dengan menguji apakah φ(f) tegak lurus ruang nol ΔA. Anggota fase punya residu setingkat lantai noise, sedangkan bukan anggota tidak. Lihat `figures/e9_acil_membership.png` dan `results_memtest_acil.json` (`memtest.py`, sekitar 4 detik per fase; ΔA dihitung ulang di laptop dari embedding yang sama):

  | fase | γ | rank Weyl | **anggota di n teratas (dari 60.000)** | AUC | residu anggota (median / maks) | residu bukan anggota (min) | celah |
  |---|---|---|---|---|---|---|---|
  | 5kelas_n200 | 10 | 200/200 | **200/200** | 1.00000 | 2.4·10⁻⁶ / 2.5·10⁻⁵ | 8.8·10⁻³ | 360× |
  | 1kelas_n200 | 10 | 200/200 | **200/200** | 1.00000 | 1.3·10⁻⁵ / 7.2·10⁻⁵ | 1.4·10⁻² | 197× |
  | 1kelas_n200 | 1 | 200/200 | **200/200** | 1.00000 | 6.5·10⁻⁵ / 3.2·10⁻⁴ | 1.4·10⁻² | 45× |
  | 1kelas_n200 | 0.1 | 154/200 | **199/200** | 0.99999 | 9.4·10⁻³ / 2.1·10⁻² | 1.7·10⁻² | tumpang tindih |

  - **Pada γ ≥ 1 semua anggota (200/200) menempati peringkat teratas dari 60.000**, tanpa satu pun salah. Residu anggota terbesar dan residu bukan anggota terkecil terpisah 45–360×, jadi penyerang juga tahu persis di mana harus memotong. Kemiripan kelas pun tidak mengecoh: pada 1kelas_n200 γ = 10, 20 bukan anggota dengan residu terkecil semuanya citra dari kelas yang sama dengan anggota (sandal), tetapi tetap terpisah jauh.
  - **γ = 0.1 tidak menolong**: rekonstruksi hanya memberi 67/200, tetapi uji ini masih menempatkan 199/200 anggota di 200 peringkat teratas (AUC 0.99999), walau rank Weyl hanya 154.
  - Jadi begitu penyerang punya kumpulan kandidat, **keanggotaan setiap sampel fase bocor praktis total**. Rekonstruksi LP/SLA tetap penting karena tidak butuh kumpulan kandidat dan menghasilkan embedding-nya sendiri.

### 4. Pertahanan noise (memori klien C + E, E simetris Gaussian; d = 196, D = 512, n = 50)
Lihat `figures/e9_noise_defense.png`.

| σ / median‖φ‖² | η | rank | bocor eksak (<10⁻⁶) | bocor < 1% | bocor < 10% | diterima tapi salah | akurasi (γ pembela) | akurasi (γ=10 tetap) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.8e-10 | 50 | 50/50 | 50/50 | 50/50 | 0 | 83.84% | 83.84% |
| 1e-10 | 2.6e-07 | 50 | 39/50 | 39/50 | 39/50 | 0 | 83.85% | 83.84% |
| 1e-08 | 2.6e-05 | 50 | 10/50 | 45/50 | 45/50 | 0 | 83.85% | 83.84% |
| 1e-06 | 2.6e-03 | 50 | 0/50 | 13/50 | 13/50 | 0 | 83.85% | 83.84% |
| 0.0001 | 2.6e-01 | 50 | 0/50 | 0/50 | 1/50 | 2 | 83.85% | 83.84% |
| 0.001 | 3.1e-01 | 23 | 0/50 | 0/50 | 0/50 | 0 | 83.84% | 83.84% |
| 0.01 | 2.1e-01 | 4 | 0/50 | 0/50 | 0/50 | 0 | 83.88% | 83.88% |
| 0.1 | 1.5e-01 | 1 | 0/50 | 0/50 | 0/50 | 0 | 82.36% | 31.92% |
| 1 | 1.0e+00 | 0 | 0/50 | 0/50 | 0/50 | 0 | 78.91% | 43.89% |
| 10 | 1.0e+00 | 0 | 0/50 | 0/50 | 0/50 | 0 | 73.79% | 22.91% |

- **Tabel di atas memakai batas 400 detik per tingkat.** Di σ = 10⁻⁸, 10⁻⁶ dan 10⁻⁴ batas itu habis, jadi angka bocornya hanya **batas bawah**. Verifikasi tanpa batas waktu ketat di Kaggle CPU (setiap kandidat disimpan). Run pertama (`kaggle_out/noise/`, `noise2/`; batas 3 jam, berhenti setelah 60 gagal beruntun) memakai toleransi min(0.2, 10η). Run ulang (`kaggle_out/noise3/`; batas 5 jam, 150 gagal beruntun) memakai batas toleransi 0.02. **Dengan batas 0.02, semua 50 sampel pulih sampai σ = 10⁻⁴**; angka rendah pada run pertama (1–8/50) adalah artefak toleransi yang sama seperti pada ACIL:
  | σ / median‖φ‖² | rank Weyl | tol dipakai | **re-id benar** | salah tunjuk / duplikat | < 1% | < 10% | median galat | berhenti | waktu |
  |---|---|---|---|---|---|---|---|---|---|
  | 10⁻⁶ | 50 | 0.0261 | **50/50** | 0 / 0 | 50/50 | 50/50 | 0.01% | selesai (rank habis) | 31 mnt |
  | 3.0·10⁻⁶ | 50 | 0.0783 | **8/50** | 0 / 1 | 1/50 | 2/50 | 17.19% | gagal beruntun | 111 mnt |
  | 3.0·10⁻⁶ | 50 | 0.02 (batas 0.02) | **50/50** | 0 / 0 | 50/50 | 50/50 | 0.04% | selesai (rank habis) | 59 mnt |
  | 10⁻⁵ | 50 | 0.2 | **1/50** | 0 / 9 | 0/50 | 0/50 | 17.68% | gagal beruntun | 138 mnt |
  | 10⁻⁵ | 50 | 0.02 (batas 0.02) | **50/50** | 0 / 0 | 50/50 | 50/50 | 0.14% | selesai (rank habis) | 81 mnt |
  | 3.0·10⁻⁵ | 50 | 0.2 | **1/50** | 2 / 0 | 0/50 | 0/50 | 51.17% | gagal beruntun | 81 mnt |
  | 3.0·10⁻⁵ | 50 | 0.02 (batas 0.02) | **50/50** | 0 / 0 | 49/50 | 50/50 | 0.44% | selesai (rank habis) | 77 mnt |
  | 10⁻⁴ | 50 | 0.2 | **2/50** | 2 / 0 | 0/50 | 1/50 | 54.06% | gagal beruntun | 49 mnt |
  | 10⁻⁴ | 50 | 0.02 (batas 0.02) | **50/50** | 0 / 0 | 8/50 | 50/50 | 1.57% | selesai (rank habis) | 69 mnt |
  | 3.0·10⁻⁴ | 41 | 0.02 (batas 0.02) | **0/50** | 0 / 0 | 0/50 | 0/50 | – | gagal beruntun | 104 mnt |
  | 10⁻³ | 23 | 0.2 | **0/50** | 0 / 0 | 0/50 | 0/50 | – | gagal beruntun | 26 mnt |
  | 10⁻³ | 23 | 0.02 (batas 0.02) | **0/50** | 0 / 0 | 0/50 | 0/50 | – | gagal beruntun | 78 mnt |
- σ dinyatakan relatif terhadap ‖φ‖² median. Sensitivitas DP Δ = max‖φ‖² = 2.65 × median. Untuk DP (ε = 1, δ = 10⁻⁵) dengan Analyze Gauss (Dwork dkk., STOC 2014) dibutuhkan σ ≈ 4.84Δ ≈ **12.8** dalam satuan ini.
- **Akurasi dihitung dengan γ pilihan pembela** (validasi pada 5.000 data latih terakhir). Dengan γ = 10 tetap, akurasi anjlok ke 23–44% pada σ ≥ 0.1, karena Cfull + E + γI menjadi **tidak definit**. Itu artefak, bukan biaya noise yang sebenarnya.
- **Uji keanggotaan pada memori ber-noise** (uji ruang nol yang sama, kumpulan 60.000 citra latih, `results_memtest_noise.json`, `figures/e9_noise_membership.png`). "Rank Weyl" berarti penyerang menaksir sendiri rank sinyal; "n diketahui" berarti penyerang tahu klien punya 50 sampel. Kolom rekonstruksi memakai angka tanpa batas waktu ketat bila ada; tanda ≥ berarti batas bawah dari run 400 detik:

  | σ / median‖φ‖² | rank Weyl | keanggotaan, rank Weyl: anggota di 50 teratas | AUC | keanggotaan, n diketahui: anggota di 50 teratas | AUC | rekonstruksi: re-id benar (galat < 1%) | akurasi (γ pembela) |
  |---|---|---|---|---|---|---|---|
  | 0 | 50 | **50/50** | 1.0000 | **50/50** | 1.0000 | 50/50 | 83.84% |
  | 10⁻⁸ | 50 | **50/50** | 1.0000 | **50/50** | 1.0000 | ≥ 45/50 | 83.85% |
  | 10⁻⁶ | 50 | **50/50** | 1.0000 | **50/50** | 1.0000 | 50/50 (50) | 83.85% |
  | 10⁻⁵ | 50 | **50/50** | 1.0000 | **50/50** | 1.0000 | 50/50 (50) | – |
  | 10⁻⁴ | 50 | **50/50** | 1.0000 | **50/50** | 1.0000 | 50/50 (8) | 83.85% |
  | 3.0·10⁻⁴ | 41 | **40/50** | 0.9995 | **50/50** | 1.0000 | 0/50 (0) | – |
  | 10⁻³ | 23 | **8/50** | 0.9543 | **41/50** | 0.9998 | 0/50 (0) | 83.84% |
  | 3.0·10⁻³ | 10 | **1/50** | 0.7967 | **8/50** | 0.9784 | – | – |
  | 10⁻² | 4 | **1/50** | 0.6441 | **0/50** | 0.8647 | 0/50 | 83.88% |
  | 3.0·10⁻² | 3 | **0/50** | 0.6053 | **0/50** | 0.7131 | – | – |
  | 10⁻¹ | 1 | **0/50** | 0.5619 | **0/50** | 0.6398 | 0/50 | 82.36% |
  | 1 | 0 | **0/50** | 0.5000 | **1/50** | 0.5837 | 0/50 | 78.91% |
  | 10 | 0 | **0/50** | 0.5000 | **0/50** | 0.5322 | 0/50 | 73.79% |

- **Penyerang yang tahu n** (`noise_known_n.py`): mengupas di subruang top-50 dari C + E, bukan di subruang rank Weyl. Ini relevan di σ = 3·10⁻⁴ dan 10⁻³, tempat rank Weyl (41, 23) lebih kecil dari n. Run Kaggle pertama dibatasi 3 jam; lanjutannya di laptop dengan batas 10 jam dan 300 gagal beruntun (`laptop_out/noise_knownn/`):

  | σ / median‖φ‖² | tol | tempat (batas waktu) | diterima | **re-id benar** | salah tunjuk / duplikat | < 10% | median galat | sisa rank | berhenti | waktu |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 3.0·10⁻⁴ | 0.015 | laptop, 1 thread/run (10 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 46 mnt |
  | 3.0·10⁻⁴ | 0.02 | laptop, 1 thread/run (10 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 78 mnt |
  | 3.0·10⁻⁴ | 0.025 | laptop, 1 thread/run (10 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 104 mnt |
  | 3.0·10⁻⁴ | 0.03 | Kaggle, 4 run berbagi 4 vCPU (3 jam) | 42 | **39/50** | 2 / 1 | 32/50 | 6.7% | 8 | **batas waktu → batas bawah** | 180 mnt |
  | 3.0·10⁻⁴ | 0.03 | laptop, 1 thread/run (10 jam) | 41 | **38/50** | 2 / 1 | 31/50 | 6.9% | 9 | gagal beruntun | 87 mnt |
  | 3.0·10⁻⁴ | 0.035 | laptop, 1 thread/run (10 jam) | 42 | **38/50** | 2 / 2 | 25/50 | 8.2% | 8 | gagal beruntun | 216 mnt |
  | 3.0·10⁻⁴ | 0.04 | laptop, 1 thread/run (10 jam) | 45 | **38/50** | 6 / 1 | 17/50 | 12.0% | 5 | gagal beruntun | 228 mnt |
  | 3.0·10⁻⁴ | 0.05 | Kaggle, 4 run berbagi 4 vCPU (3 jam) | 11 | **11/50** | 0 / 0 | 4/50 | 11.0% | 39 | **batas waktu → batas bawah** | 181 mnt |
  | 3.0·10⁻⁴ | 0.05 | laptop, 1 thread/run (10 jam) | 16 | **16/50** | 0 / 0 | 9/50 | 9.0% | 34 | gagal beruntun | 228 mnt |
  | 3.0·10⁻⁴ | 0.06 | laptop, 1 thread/run (10 jam) | 6 | **6/50** | 0 / 0 | 1/50 | 13.2% | 44 | gagal beruntun | 240 mnt |
  | 3.0·10⁻⁴ | 0.08 | laptop, 1 thread/run (10 jam) | 5 | **5/50** | 0 / 0 | 1/50 | 18.8% | 45 | gagal beruntun | 244 mnt |
  | 10⁻³ | 0.05 | Kaggle, 4 run berbagi 4 vCPU (3 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 117 mnt |
  | 10⁻³ | 0.05 | laptop, 1 thread/run (10 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 95 mnt |
  | 10⁻³ | 0.07 | laptop, 1 thread/run (10 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 174 mnt |
  | 10⁻³ | 0.1 | Kaggle, 4 run berbagi 4 vCPU (3 jam) | 5 | **3/50** | 1 / 1 | 0/50 | 49.2% | 45 | **batas waktu → batas bawah** | 180 mnt |
  | 10⁻³ | 0.1 | laptop, 1 thread/run (10 jam) | 5 | **3/50** | 1 / 1 | 0/50 | 50.1% | 45 | gagal beruntun | 124 mnt |
  | 10⁻³ | 0.15 | laptop, 1 thread/run (10 jam) | 6 | **2/50** | 3 / 1 | 0/50 | 65.6% | 44 | gagal beruntun | 183 mnt |
  | 10⁻³ | 0.2 | laptop, 1 thread/run (10 jam) | 4 | **1/50** | 3 / 0 | 0/50 | 64.1% | 46 | gagal beruntun | 127 mnt |
  | 10⁻³ | 0.3 | laptop, 1 thread/run (10 jam) | 0 | **0/50** | 0 / 0 | 0/50 | – | 50 | gagal beruntun | 183 mnt |

- **Jendela toleransi penyerang yang tahu n sempit.** Di σ = 3·10⁻⁴: tol ≤ 0.025 → 0 (semua kandidat ditolak, karena noise lebih besar dari toleransi); tol 0.03–0.04 → 38/50 benar (galat median 7–12%, 2–6 salah tunjuk); tol 0.05, 0.06, 0.08 → hanya 16, 6, 5, semuanya benar tetapi kasar (galat median 9–19%), lalu run berhenti dengan sisa rank 34–45. Kemungkinan besar deflasi dengan kandidat yang kasar mencemari sisa subruang. Di σ = 10⁻³ setiap tol dari 0.05 sampai 0.3 (0.05, 0.07, 0.1, 0.15, 0.2, 0.3) memberi paling banyak 3 benar, tidak satu pun dengan galat < 10%. Jadi σ = 10⁻³ menghentikan kedua penyerang.

- **Tidak ada jendela gratis bila penyerang punya kumpulan kandidat.** Dengan batas toleransi 0.02, rekonstruksi masih memulihkan 50/50 sampai σ = 10⁻⁴ dan berhenti total mulai σ = 3·10⁻⁴, tepat ketika rank Weyl turun di bawah n (41 dan 23). Penyerang yang tahu n masih memulihkan sebagian besar sampel di 3·10⁻⁴ (tabel n diketahui di atas) dan baru gagal di 10⁻³. Akurasi tetap 83.8–83.9% sampai σ = 10⁻², jadi σ = 10⁻³ menghentikan kedua penyerang rekonstruksi tanpa biaya. Tetapi pada σ = 3·10⁻⁴ uji ruang nol masih menemukan 40/50 anggota (**50/50 bila n diketahui**), dan pada 10⁻³ masih 41/50 bila n diketahui (AUC 0.9998). Pada 10⁻² tidak ada anggota di 50 teratas, tetapi AUC masih 0.86, jadi keanggotaan tetap bocor secara statistik. AUC baru turun ke 0.58–0.64 pada σ = 0.1–1, dan dua tingkat ini sudah menurunkan akurasi 1.5–5 poin. Pada σ = 10 (dekat DP formal σ ≈ 12.8) AUC 0.53 dengan akurasi ~74% (−10 poin). Batasnya: uji ini hanya satu penyerang; AUC mendekati 0.5 bukan jaminan formal, hanya DP yang memberi jaminan.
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
