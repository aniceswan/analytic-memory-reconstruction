# ☁️ Kaggle kernels

The 32 kernels behind the runs that take hours. Kaggle gives free CPU sessions with 4 vCPU and up to 12 h each, five at a time. Each kernel is pushed from this folder and writes a checkpoint every 10–15 min; its output is downloaded into [`kaggle_out/`](../kaggle_out/).

<sub>← [E9](../README.md) · outputs: [kaggle_out/](../kaggle_out/README.md)</sub>

Every folder is one kernel: `kernel-metadata.json` (what Kaggle needs) plus `run_kaggle.py` (what runs).
Each kernel attaches a code dataset with `attack.py`, `run.py` and the Fashion-MNIST files, copies them to
`/tmp`, and runs one experiment under a watchdog. The watchdog stops cleanly before the 12-hour limit, and a
checkpoint is written to `/kaggle/working` every 10–15 minutes, so a session that is cut can be resumed.

## 🗂️ Kernel families

| Family | Kernels | What it runs | Output folder | Paper |
|---|---|---|---|---|
| `acil` | 1 | first long ACIL runs (10 h budget, stop after 60 failures; all four phases in one session) | `kaggle_out/acil/` | §V-C, history |
| `e9-acilmax-<phase>-g<γ>` | 4 | complete ACIL runs, τ_max = 0.2 | `kaggle_out/acilmax/` | Table I |
| `…-tol01`, `…-tol005` | 5 | the same with τ_max = 0.1 / 0.05 | `kaggle_out/acilmax/`, `acilmax2/` | Table I |
| `…-tol002` | 4 | the same with τ_max = 0.02 | `kaggle_out/acilmax2/`, `acilmax3/` | Table I |
| `…-n200-s2`, `-s3`, `-s2-g1`, `5kelas-n200-s2` | 4 | other random draws of the phase, τ_max = 0.02 | `kaggle_out/acilmax4/`, `acilmax5/` | §V-C |
| `…-n400-tol002` | 1 | a phase of 400 (stopped by the time limit: 41/400, 0 wrong) | `kaggle_out/acilmax4/` | RESULTS_LOG |
| `e9-acil-knownn-g01`, `-g01-tight`, `-g001`, `-g0001` | 4 | attacker who knows n, γ = 0.1 / 0.01 / 0.001 | `kaggle_out/acil_knownn/` | §V-C, Table I † |
| `e9-repeel-<phase>-g<γ>` | 4 | second pass that restarts from ΔA with the first pass's candidates | `kaggle_out/repeel/` (γ = 0.1, the case where it matters) | §V-C |
| `noise`, `e9-noise-long2` | 2 | noise defense, τ_max = 0.2 (the old cap) | `kaggle_out/noise/`, `noise2/` | Fig. 3, dotted line |
| `e9-noise-tol002` | 1 | noise defense, τ_max = 0.02 | `kaggle_out/noise3/` | Fig. 3 |
| `e9-noise-knownn` | 1 | noise defense, attacker who knows n | `kaggle_out/noise_knownn/` | §V-E |
| `e9-phase2-capacity` | 1 | full peeling at n = 200…300, d = 196, D = 512 | `kaggle_out/phase2cap/` | Fig. 4 (hollow stars) |

<details>
<summary><b>▶️ Running one again (click to open)</b></summary>

```bash
# 1. upload the code (attack.py, run.py, acil_known_n.py + Fashion-MNIST *-ubyte files) as a private dataset
# 2. change the owner in kernel-metadata.json ("id", "dataset_sources", "kernel_sources") to your username
kaggle kernels push   -p kaggle/e9-acilmax-1kelas-g10-tol002
kaggle kernels status <you>/e9-acilmax-1kelas-g10-tol002
kaggle kernels output <you>/e9-acilmax-1kelas-g10-tol002 -p kaggle_out/acilmax2/1kelas-g10-tol002
```

`run_kaggle_template.py`, `run_kaggle_acilmax_template.py` and `run_kaggle_repeel_template.py` are the
templates the kernel folders were generated from (`__ARGS__`, `__RESUME__` are filled in).

</details>

> ⚠️ Kaggle's 4 vCPU round ΔA differently from a laptop with 2 threads (relative error 7.5·10⁻⁵ against
> 1.5·10⁻⁴ at γ = 0.1). Compare runs only within one machine type; see [E9 › rounding](../README.md).
