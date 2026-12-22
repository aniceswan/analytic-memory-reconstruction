<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/pipeline-dark.svg">
  <img alt="The six steps of the peeling attack" src="../../docs/assets/pipeline-light.svg" width="100%">
</picture>

# 🧪 E9 · The memory leak

All the code and every result behind the paper. **Start with the table below**: one row per question the paper
answers.

<sub>← [main README](../../README.md) · full result log (Indonesian): [RESULTS_LOG.md](RESULTS_LOG.md)</sub>

## The six experiments in one table

| # | Question | Setting | Answer | Command |
|---|---|---|---|---|
| 1 | Can a direct memory C = ΦᵀΦ be inverted? | d = 784, D = 4096, n = 100 | **yes, 100/100 to 10⁻¹²** in 73 s | `run.py demo` |
| 2 | Are linear features safe? | same, φ = Gᵀx | **yes**: ghosts OX give the same memory (6.5·10⁻¹⁶) | `run.py linear` |
| 3 | How many samples can a memory hide? | d = 196, D = 512 | **at most n* = D − d = 316**, minus one per neuron that is dead for the whole phase | `run.py phase`, `identifiability_check.py` |
| 4 | Does ACIL's R_k = (A_k + γI)⁻¹ protect the phase? | frozen MLP, D = 2048, n = 200 | **no, 200/200** re-identified, 0 wrong (τ ≤ 0.05, γ ≥ 1) | `run.py acil_max …` |
| 5 | Does a small γ, or knowing n, change that? | γ = 0.1 … 0.001 | Weyl rule fooled (36–68); **knowing n gives 183–197/200** | `acil_known_n.py` |
| 6 | Can noise defend? | client memory, n = 50 | reconstruction stops at σ = 10⁻³; **membership does not** | `run.py noise_long …`, `memtest.py` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/chart-tolerance-dark.png">
  <img alt="Tolerance decides the ACIL outcome: 200/200 with no wrong candidate once τ ≤ 0.05" src="../../docs/assets/chart-tolerance-light.png" width="100%">
</picture>

<details>
<summary><b>📈 Experiment 4 in detail: Table I of the paper (click to open)</b></summary>

`correct + wrong + left` adds up to the rank the attack works with, so each row shows where every direction of
the span went.

| Phase | γ | τ_max | correct | wrong | left | min |
|---|---:|---:|---:|---:|---:|---:|
| 1 class | 10 | 0.2 | 141 | 40 | 19 | 482 |
| | | 0.1 | 171 | 18 | 11 | 393 |
| | | 0.05 | **200** | 0 | 0 | 217 |
| | | 0.02 | **200** | 0 | 0 | 169 |
| 5 classes | 10 | 0.2 | 149 | 40 | 11 | 347 |
| | | 0.1 | 183 | 13 | 4 | 318 |
| | | 0.02 | **200** | 0 | 0 | 166 |
| 1 class | 1 | 0.2 | 141 | 42 | 18 | 440 |
| | | 0.1 | 176 | 19 | 6 | 296 |
| | | 0.02 | **200** | 0 | 1 | 180 |
| 1 class | 0.1 | 0.2 | 67 | 54 | 22 | 206 |
| | | 0.1 | 68 | 53 | 22 | 185 |
| | | 0.02 | 36 | 45 | 62 | 570 |
| | | 0.05 † | 193 | 4 | 3 | 289 |
| | | 0.02 † | 197 | 2 | 1 | 195 |

† the attacker keeps the top 200 eigenvectors (knows n) instead of the Weyl rank.<br>
Four more random phases (two 1-class and one 5-class at γ = 10, one 1-class at γ = 1; τ_max = 0.02) all give
**200/200, 0 wrong**.

</details>

## 🧩 How the code fits together

| Layer | Files | Role |
|---|---|---|
| **attack** | [`attack.py`](attack.py) | `subspace_weyl` (eigendecomposition + rank) → `lp_vertex`, `refine` (vertex LP + null space) → `sla` (LCP as LPs) → `pals` (least squares) → **`peel_lcp`** (verify, deflate, repeat) |
| **experiments** | [`run.py`](run.py), [`acil_known_n.py`](acil_known_n.py), [`noise_known_n.py`](noise_known_n.py), [`memtest.py`](memtest.py) | build the memories from Fashion-MNIST, call the attack, write `results_*.json` |
| **reporting** | [`paper_figs.py`](paper_figs.py), [`fill_readme.py`](fill_readme.py), [`../../docs/make_assets.py`](../../docs/make_assets.py) | paper figures, result log, README pictures, all from the JSON files |

## 📁 Files

| File | What it is |
|---|---|
| [`attack.py`](attack.py) | The attack. `peel_lcp` is Algorithm 1 of the paper: Weyl rank, then LP vertex or SLA, then PALS, verification (span residual + PSD certificate) and rank-one deflation. |
| [`run.py`](run.py) | All experiments: `python3 run.py <name>`. The docstring lists them; the long runs take `cfg γ max_fail budget τ_max`. |
| [`acil_known_n.py`](acil_known_n.py) | ACIL attacker who keeps the top-n eigenvectors. Checkpoints every 10 min, resumes on restart. |
| [`noise_known_n.py`](noise_known_n.py) | The same attacker against the noisy client memory. |
| [`memtest.py`](memtest.py) | Null-space membership test, `acil <run_dir>` or `noise <σ …>`. |
| [`paper_figs.py`](paper_figs.py) | The figures of the paper. |
| [`fill_readme.py`](fill_readme.py) | Rebuilds the result tables of `RESULTS_LOG.md` from the JSON files. |
| [`identifiability_check.py`](identifiability_check.py) | Why σ_min is zero at n = 316: dead neurons, not the count itself. |
| [`whitened_peel.py`](whitened_peel.py) | The peeling attack for inverse memories in the coordinates R₀φ(x), which avoids amplifying the rounding error. |
| [`whitened_pixels.py`](whitened_pixels.py) | The whitened attack on the pixel-space ACIL memory: 99 of 100 images from float32 inverses. |
| [`parallel_peel.py`](parallel_peel.py), [`ipm.py`](ipm.py) | The fast variant: parallel trials and a dense interior-point LP solver. |
| [`replicate_acil.py`](replicate_acil.py), [`replicate_noise.py`](replicate_noise.py), [`sla_trials.py`](sla_trials.py) | New random draws: ACIL phases (also CIFAR-100 with ACIL's published settings), noise, single SLA trials. |
| [`replication/`](replication/) | Their results. `controls/` holds the runs that separate tolerance, rounding and solver. |
| [`external/`](external/README.md) | The STSA test on CIFAR-100: code, recovered vectors and results. |
| `results_*.json` | Laptop results (demo, linear, phase, noise accuracy, membership …). |
| `scores_memtest_*.npz`, `demo_images.npz`, `linear_ghosts.npz` | Saved arrays behind Fig. 1, Fig. 2 and the ghost picture. |
| [`kaggle/`](kaggle/README.md) | The 32 Kaggle kernels used for the runs that take hours. |
| [`kaggle_out/`](kaggle_out/README.md) | Their outputs. |
| [`laptop_out/`](laptop_out/README.md) | Known-n sweeps run on the laptop. |

<details>
<summary><b>🛡️ Reading the result files safely</b></summary>

Every array is a plain `.npz` file. Load it with `np.load(path, allow_pickle=False)`; nothing in this
repository needs pickle. The JSON files are flat dictionaries. Their field names are explained in
[`kaggle_out/README.md`](kaggle_out/README.md#-what-is-in-a-result-file).

</details>

<details>
<summary><b>🔢 Rounding matters: one memory, three ranks</b></summary>

The ACIL memory at γ = 0.1 has condition number 8.7·10¹⁰, so the rounding error of ΔA depends on how the
BLAS splits the work:

```
 copy of the memory                         rel. error of ΔA     Weyl rank kept
 laptop, OMP = 2  (known-n laptop runs)       1.5·10⁻⁴            106
 Kaggle, 4 vCPU   (Table I, known-n Kaggle)   7.5·10⁻⁵            143
 laptop, recomputed for the membership test   —                   154
```

This is why all laptop ACIL runs use `OMP_NUM_THREADS=2`, and why the paper names the copy of the memory
behind each number.

</details>
