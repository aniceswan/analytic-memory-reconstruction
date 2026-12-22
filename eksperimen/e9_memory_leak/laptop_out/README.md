# 💻 Laptop runs

Two sweeps of the attacker who knows n, run on the laptop.

<sub>← [E9](../README.md) · file format: [kaggle_out/README.md](../kaggle_out/README.md#-what-is-in-a-result-file)</sub>

```
 laptop_out/
 ├── acil_knownn/    attacker who knows n on a laptop copy of the γ = 0.1 memory (OMP = 2, Weyl rank 106)
 └── noise_knownn/   tolerance sweep of the known-n attacker against the noisy client memory
```

## acil_knownn: even with twice the rounding error

| τ_max | correct / 200 | wrong | median error |
|---:|---:|---:|---:|
| 0.01 | **196** | 1 | 0.25 % |
| 0.02 | 190 | 6 | 0.59 % |
| 0.05 | 182 | 13 | 0.55 % |

This copy of the memory has twice the rounding error of the Kaggle copy, and the Weyl rule keeps only 106
directions. Knowing n = 200 is still enough. The log files of the γ = 0.01 and 0.001 runs, which were
interrupted by a reboot, are kept for completeness; the finished runs are in `kaggle_out/acil_knownn/`.

## noise_knownn: a narrow window at σ = 3·10⁻⁴

| τ_max | 0.015 | 0.02 | 0.025 | **0.03** | **0.035** | **0.04** | 0.05 | 0.06 | 0.08 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| σ = 3·10⁻⁴, re-identified / 50 | 0 | 0 | 0 | **38** | **38** | **38** | 16 | 6 | 5 |

At σ = 10⁻³, every τ_max from 0.05 to 0.3 re-identifies at most 3, and none of them within 10 % error.

Too tight a tolerance rejects every candidate, because the noise already pushes the true samples out of the span.
Too loose a tolerance lets wrong ones through, and the run stops early. Only τ_max = 0.03–0.04 works. At σ = 10⁻³
nothing works, which is where the paper says noise stops both attackers.
