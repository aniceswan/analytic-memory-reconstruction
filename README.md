<h1 align="center">Reconstructing Training Data from the<br>Autocorrelation Memory of Analytic Learning</h1>

<h3 align="center"><i>via Eigendecomposition, Null Spaces, and Linear Programming</i></h3>

<p align="center">
  <img alt="course" src="https://img.shields.io/badge/IF2123-Linear%20Algebra%20%26%20Geometry-257de0?style=for-the-badge">
  <img alt="ITB" src="https://img.shields.io/badge/ITB-2026%2F2027-1f2328?style=for-the-badge">
  <img alt="result" src="https://img.shields.io/badge/recovered-100%2F100%20images-00b894?style=for-the-badge">
  <img alt="python" src="https://img.shields.io/badge/python-NumPy%20%C2%B7%20SciPy%20%C2%B7%20HiGHS-f47230?style=for-the-badge">
</p>

<p align="center">
  <a href="#-how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="eksperimen/e9_memory_leak/"><b>Code</b></a> &nbsp;·&nbsp;
  <a href="#-run-it-yourself"><b>Run it</b></a> &nbsp;·&nbsp;
  <a href="#-faq"><b>FAQ</b></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/teaser-dark.png">
  <img alt="Left: 100 private Fashion-MNIST images. Middle: the only thing the attacker holds, the memory C = ΦᵀΦ, whose spectrum has exactly 100 eigenvalues and then a cliff of 12 orders of magnitude. Right: the same 100 images, recovered with a maximum relative error of 1e-12." src="docs/assets/teaser-light.png" width="100%">
</picture>

> [!IMPORTANT]
> Analytic class-incremental learning (ACIL) discards its training images and keeps one matrix,
> **R = (A + γI)⁻¹**. Its authors write that *"it is impossible to reverse-engineer the process to obtain the
> original samples based on the R_k only."* **Two snapshots of R are enough to get them back**, using nothing
> beyond the IF2123 syllabus: eigendecomposition, null spaces, least squares and linear programming.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/highlights-dark.svg">
  <img alt="100/100 images from a direct memory; 200/200 ACIL samples re-identified, 0 wrong; 183–197 of 200 with a tiny γ if the attacker knows n; 50/50 members found under noise that stops reconstruction." src="docs/assets/highlights-light.svg" width="100%">
</picture>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/peeling-dark.gif">
    <img src="docs/assets/peeling-light.gif" alt="Animation: the 100 private images reappear one by one while the rank of the memory drops from 100 to 0" width="72%">
  </picture>
  <br><sub><b>The peeling attack, live.</b> A real run of <code>run.py demo</code> (73 s on a laptop): every step removes one rank from the memory and hands back one private image.</sub>
</p>

## 🧭 How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <img alt="Six steps: two snapshots, difference ΔA, span by eigendecomposition, activation pattern by LP or SLA, input by least squares, verify and deflate; repeat until the span is empty." src="docs/assets/pipeline-light.svg" width="100%">
</picture>

1. The difference of two memories is a sum of outer products of the private feature vectors, **ΔA = Σ φᵢφᵢᵀ**.
2. Its eigenvectors span exactly those vectors. Weyl's inequality says how many eigenvalues are real signal and how many are rounding.
3. Every private sample passes through a ReLU, so it is a **complementary solution** of a linear complementarity
   problem over that span. A linear program (or Mangasarian's SLA, a sequence of LPs) finds its activation pattern.
4. Least squares on the active neurons gives the input. A rank-one update removes the sample, and the loop starts again.

<details>
<summary><b>Why linear features would have been safe</b></summary>
<br>

With φ = Gᵀx, any orthogonal mix OX of the data gives the *same* memory (difference 6.5·10⁻¹⁶), so the data
are lost. The ReLU breaks that symmetry: with it, the two memories differ by 0.71. A ghost cannot have exactly
the right zeros.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ghosts-dark.png">
  <img src="docs/assets/ghosts-light.png" alt="Eight real images and their ghosts, which produce an identical linear-feature memory" width="100%">
</picture>
</details>

<details>
<summary><b>How many samples can a memory hide? n + d ≤ D</b></summary>
<br>

For a fixed activation pattern, a sample and its coordinates in the span solve a linear system with D equations
and d + n unknowns. By rank–nullity it has a unique solution only while **n ≤ n\* = D − d**. Past that a null
space opens, and the span alone no longer pins the samples down.
</details>

## 📊 Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-tolerance-dark.png">
  <img alt="Stacked bars: at a tolerance cap of 0.2 the attack re-identifies 141 to 149 of 200 samples with about 40 wrong; at 0.05 or 0.02 it re-identifies all 200 with none wrong, for one class, five classes, γ = 10 and γ = 1." src="docs/assets/chart-tolerance-light.png" width="100%">
</picture>

> [!TIP]
> **The verification tolerance, not the memory, decides the outcome.** A wrong candidate poisons the deflation and the errors cascade, so a tight tolerance that rejects it early gets **200/200 with 0 wrong**. Four more random phases give the same result. How tight is tight enough depends on the copy of the memory: recomputed on a laptop, the same phase needs a cap of 0.005 or less, and two of three phases with a newly trained backbone need the whitened version ([`whitened_peel.py`](eksperimen/e9_memory_leak/whitened_peel.py)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-gamma-dark.png">
  <img alt="Line chart over γ = 10, 1, 0.1, 0.01, 0.001: directions kept by the Weyl rule fall from 200 to 37, but an attacker who knows n still re-identifies 200, 200, 197, 197 and 183." src="docs/assets/chart-gamma-light.png" width="100%">
</picture>

> [!WARNING]
> **A small γ is not a defense.** It inflates the condition number to 8.7·10¹⁰ and beyond, rounding hides eigenvalues, and the rank rule gives up. An attacker who simply knows the phase size keeps 200 eigenvectors and re-identifies **183–197 of 200**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-noise-dark.png">
  <img alt="Noise sweep: reconstruction recovers 50 of 50 up to σ = 1e-4 and none from 3e-4; membership with a known n still finds 41 of 50 at 1e-3; test accuracy stays near 83.9 % until σ = 1e-2." src="docs/assets/chart-noise-light.png" width="100%">
</picture>

> [!CAUTION]
> **Noise stops reconstruction, not membership.** σ = 10⁻³ stops both reconstruction attackers at no cost in accuracy. A single null-space projection still picks out 41 of the 50 members. Formal differential privacy needs σ ≈ 12.8.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-capacity-dark.png">
  <img alt="Capacity: the smallest singular value of the identifiability system falls towards zero as n approaches D − d = 316; single SLA trials stop succeeding around n = 200 to 280." src="docs/assets/chart-capacity-light.png" width="100%">
</picture>

> [!NOTE]
> **Information limit vs. algorithm.** The span determines the samples up to n\* = 316 at most, as rank–nullity predicts (each neuron that is inactive for the whole phase lowers this by one). The algorithm finds them up to about 200–250. Between 250 and 316 the samples are still determined, but the algorithm does not find them: a computational gap, not an information gap. No run ever accepted a wrong sample.

<details>
<summary><b>All numbers in one table</b></summary>
<br>

| Experiment | Setting | Result |
|---|---|---|
| Direct memory C = ΦᵀΦ | d = 784, D = 4096, n = 100 | **100/100**, max relative error 1.0·10⁻¹², 73 s |
| Pixel-space ACIL, float64 / float32 | n = 100 | 99/100 (92/100 with other library versions) · float32: 0/100 with Algorithm 1 as written, **99/100, 0 wrong** with the whitened version (two runs) |
| ACIL embeddings, τ_max ≤ 0.05, γ ≥ 1 | 1 or 5 classes, n = 200 | **200/200, 0 wrong**, median error 1.6–7.1·10⁻⁵ |
| ACIL, γ = 0.1 / 0.01 / 0.001, n known | n = 200 | 197 / 197 / 183 of 200 |
| ACIL, six newly trained backbones and buffers, whitened | γ = 10, nine phases of 200 | **200/200, 0 wrong** in all nine |
| whitened, γ = 1 | the phase of Table I and three new ones | 200, 200, 199, 199, 0 wrong |
| whitened, γ = 0.1, n known | the phase of Table I and three new ones | 199, 199, 156, 153 (0, 0, 9, 14 wrong): varies with the phase |
| whitened, both inverses stored in float32, γ = 10, n unknown | the phase of Table I and three new ones | 196, 196, 200, 192, 0 wrong |
| ACIL's published settings (ResNet-32 features, buffer 8192, γ = 0.1) | CIFAR-100, n = 50 | **50/50, 0 wrong** |
| STSA client upload, float32 | n = 20 to 200, six uploads | 668/670, 0 wrong |
| STSA client upload, float32, default client size | n = 500 and n = 1000 | **500/500 and 1000/1000**, 0 wrong |
| Same setting, photos drawn uniformly from all 50,000 | n = 200, one draw | 200/200, 0 wrong |
| Same setting, random vectors instead of photo features (uniform, Gaussian) | n = 200, one draw each | 200/200, 0 wrong |
| Same setting, chest X-rays (MedMNIST+, 64 px) | four uploads of 200, two of 500, one of 1000 | every distinct image, 0 wrong |
| Sum of five STSA uploads (secure aggregation), membership only | 5000 photos, past the capacity of 4488 | AUC 1.0 for exact copies |
| Membership from recovered vectors, altered copies | uploads of 1000 | AUC ≥ 0.998 (JPEG 95, +5 % brightness, 1-pixel shift) · 0.92–0.95 (JPEG 75) |
| Membership, null-space score | 60 000 candidates | all 200 members ranked first (γ ≥ 1), gap 45–360× |
| Noise, σ = 10⁻³ | client, n = 50 | reconstruction 0–3 · membership 41/50 · accuracy 83.8 % |
| Capacity | d = 196, D = 512 | full column rank up to n* = 316 without dead neurons, lost at 317 |

Every number comes from a result file in [`eksperimen/e9_memory_leak/`](eksperimen/e9_memory_leak/). The full log
is [`RESULTS_LOG.md`](eksperimen/e9_memory_leak/RESULTS_LOG.md).
</details>

## 🗺️ What is where

| | Folder | Inside |
|:-:|---|---|
| 🧪 | [**`eksperimen/e9_memory_leak/`**](eksperimen/e9_memory_leak/) | the attack (`attack.py`), every experiment (`run.py`), all raw results |
| ⚖️ | [`…/baselines/`](eksperimen/e9_memory_leak/baselines/) | the same memories against gradient descent, NMF, ICA, and L-BFGS |
| ☁️ | [`…/kaggle/`](eksperimen/e9_memory_leak/kaggle/) | the 32 Kaggle kernels used for the runs that take hours |
| 📦 | [`…/kaggle_out/`](eksperimen/e9_memory_leak/kaggle_out/) · [`…/laptop_out/`](eksperimen/e9_memory_leak/laptop_out/) | what those runs wrote, and how to read it |
| 🎨 | [`docs/`](docs/) | `make_assets.py` draws every picture on this page from the result files |

## ▶ Run it yourself

<details>
<summary><b>Setup and commands</b></summary>
<br>

Needs Python 3.10+, NumPy, SciPy (HiGHS), PyTorch and torchvision (to read Fashion-MNIST and train the frozen
backbone), Matplotlib and Pillow.

```bash
cd eksperimen
python3 -c "import torchvision as tv; [tv.datasets.FashionMNIST('data', train=t, download=True) for t in (True, False)]"
cd e9_memory_leak
python3 run.py demo                                     # direct memory, 100 images        ~1 min
python3 run.py linear                                   # linear features: the ghosts       seconds
python3 run.py phase                                    # identifiability vs n              ~6 min
python3 run.py acil_max 1kelas_n200 10 300 39600 0.02   # ACIL phase of 200, γ = 10          ~3 h
python3 memtest.py noise 1e-4 3e-4 1e-3                 # membership under noise            minutes
python3 ../../docs/make_assets.py                     # every picture on this page
```

ΔA is rounded differently depending on the BLAS thread count. The laptop ACIL runs used `OMP_NUM_THREADS=2`,
the Kaggle runs 4 vCPU.
</details>

## ❓ FAQ

<details><summary><b>Is this a new method?</b></summary><br>

The pieces are textbook: eigendecomposition, Weyl's inequality, ReLU as a complementarity constraint,
Mangasarian's SLA, rank-one deflation, and projection onto a null space. What is new here:

- putting them together as a peeling attack on an analytic-learning memory;
- the bound n + d ≤ D for that setting;
- the experiments.

The paper makes no "first" claim.
</details>

<details><summary><b>Does it break analytic federated learning (AFL)?</b></summary><br>

No claim. AFL clients upload Gram matrices of backbone embeddings without a random ReLU buffer, so the input
dimension exceeds D and n + d ≤ D fails.
</details>

<details><summary><b>Images or embeddings?</b></summary><br>

For a direct memory, images, to machine precision. In the ACIL setting the attack recovers 64-dimensional
embeddings of a frozen backbone. One counts as correct when its nearest neighbour among all 60 000 training
embeddings is the right image. Inverting the backbone was not tested.
</details>

<details><summary><b>How do I protect such a memory?</b></summary><br>

1. Do not release per-phase or per-client memories: one memory of more than D − d samples is not identifiable.
2. Use noise calibrated for differential privacy.
3. Do not rely on float32 storage or a small γ. Float32 stops only the unwhitened attack: the whitened one gets 99 of 100 images from the same memory.
</details>

<br>
<p align="center"><sub>Fashion-MNIST © Zalando Research (MIT) · ACIL: H. Zhuang et al., NeurIPS 2022 · every number and picture comes from a run in this repository</sub></p>
