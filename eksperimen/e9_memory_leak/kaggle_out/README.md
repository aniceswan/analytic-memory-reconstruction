# 📦 Kaggle outputs

Everything the Kaggle kernels wrote, as downloaded. Each folder holds one family of runs:

<sub>← [E9](../README.md) · kernels: [kaggle/](../kaggle/README.md)</sub>

```
 kaggle_out/
 ├── acil/          first long ACIL runs
 ├── acilmax/ ┐
 ├── acilmax2/│     Table I (τ_max = 0.2 · 0.1 · 0.05 · 0.02)
 ├── acilmax3/┘
 ├── acilmax4/ ┐    other random phases · n = 400
 ├── acilmax5/ ┘
 ├── acil_knownn/   attacker who knows n (γ = 0.1 · 0.01 · 0.001)   ← rows † of Table I
 ├── repeel/        second pass from ΔA
 ├── noise/ noise2/ noise defense, old cap 0.2
 ├── noise3/        noise defense, τ_max = 0.02                      ← Fig. 3
 ├── noise_knownn/  noise defense, attacker who knows n
 └── phase2cap/     full peeling at n = 200 … 300                    ← Fig. 4, hollow stars
```

## 📦 File types

| Pattern | Content |
|---|---|
| `results_*.json` | one run: settings, counts, errors, timing (fields below) |
| `log_*.txt` | the run's own progress log, e.g. `150/201 (10288s, lp 0, sla 150)` |
| `*.log` | Kaggle's stdout/stderr stream of the kernel (JSON lines) |
| `cands_*.npz` | every accepted candidate (`found`), its nearest training images (`nn1`, `d1`), its nearest private sample and the error to it |
| `raw_*.npz` | indices of the private phase (`phase`) and what was found (`found`) |

`base_*.npz` (the two memories, 12 MB each) and checkpoints are left out of the repository; the kernels write them again.

## 🔎 What is in a result file

Field names partly follow the Indonesian working language of the code.

| Field | Meaning |
|---|---|
| `config`, `n`, `gamma` | phase (`1kelas_n200` = 200 images of one class, `5kelas_n200` = 40 from each of five), its size, γ |
| `tol`, `tolcap` | verification tolerance τ actually used and its cap τ_max |
| `cond`, `dA_rel_error` | condition number of A + γI; relative error of the computed ΔA against the exact one |
| `rank_weyl`, `rank_used` | eigenvalues above 3·\|λ_min\|; rank the attack works with (`= n` for the known-n attacker) |
| `verified` | candidates that passed verification and were deflated |
| `cand_benar` / `cand_salah` / `cand_duplikat` | of those: **correct** (new right image) / **wrong** / **duplicate** |
| `lt_1pct`, `lt_10pct`, `median_err` | accepted samples within 1 % / 10 % relative error; median error |
| `remaining_rank` | directions of the span left when the run stopped |
| `stop` | `selesai (rank habis)` rank exhausted · `gagal beruntun` too many consecutive failures · `batas waktu` time limit |
| `via_lp`, `via_sla` | how each accepted sample was found: LP vertex or SLA |
| `rej_sla`, `rej_span`, `rej_cert` | failures: SLA did not reach complementarity / span residual too large / PSD certificate failed |
| `time`, `budget`, `max_fail` | seconds used, seconds allowed, failure limit |

In `noise_knownn/` the counts are called `benar`, `salah`, `duplikat`, and `n_err_lt_1e1` is the number within 10 % error.

<details>
<summary><b>🐍 All runs in one table (click to open)</b></summary>

```python
import glob, json
rows = []
for f in sorted(glob.glob("kaggle_out/**/results_*.json", recursive=True)):
    r = json.load(open(f))
    if isinstance(r, dict) and "cand_benar" in r:
        rows.append((f.split("/")[1], r.get("config"), r.get("gamma"), r.get("tol"),
                     r["cand_benar"], r.get("cand_salah"), r.get("remaining_rank"), r.get("stop")))
for row in rows:
    print(*row, sep="\t")
```

Run it from `eksperimen/e9_memory_leak/`. Arrays: `np.load(path, allow_pickle=False)`.

</details>
