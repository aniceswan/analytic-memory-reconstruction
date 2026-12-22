# Do standard methods already recover the samples?

Every baseline is told the number of samples `n`. Algorithm 1 is not. A sample counts as recovered when its relative error is below 1%.

| Memory | n | Algorithm 1 | Minutes | Gradient descent | Minutes |
|---|---|---|---|---|---|
| direct, D = 4096 | 100 | **100** (6 draws) | 1.5 | 83 and 95 (2 draws) | 13 |
| ACIL embeddings, γ = 10 | 200 | **200** | 1.2 | 94 (195 by nearest neighbor) | 15 |
| STSA upload | 200 | **200** | 1.2 | **200** | 7 |
| STSA upload | 1000 | **1000** | 93 | 0 (392 by nearest neighbor) | 93 |
| d = 196, D = 512 | 100 | **100** | 20 | 0 (42 within 10%) | 22 |
| d = 196, D = 512 | 200 | **200** | 52 | 0 (none within 10%) | 52 |

Other methods on the direct memory with n = 100: eigenvectors 0, FastICA 0, symmetric NMF 2 (13 min), L-BFGS 0 (13 min).

**How to read this.** The leak does not depend on our algorithm: on small uploads, plain gradient descent also finds many or all samples. On the
large upload and closer to the capacity it found none, although it ran at least as long as Algorithm 1. Shorter runs of the last two cases (22 to 25
minutes, two learning rates for STSA) also gave 0.
The optimizer was tuned only lightly, so a zero here is not a proof that gradient descent cannot work.

## Files
- `base.py` direct memory: `eig`, `ica`, `snmf`, `gd_public`, `gd_random`, `lbfgs_public`, `lbfgs_random`, and `peel` (Algorithm 1).
- `gd.py` gradient descent on the ACIL and STSA memories. `match` fits the memory itself; `white` asks the whitened features to be orthogonal.
  It reads embeddings and memories from `~/.local/share/algeo-audit`, which are not in this repository.
- `cap.py` the same whitened objective for d = 196, D = 512. `PAPER=1` uses the draw of `run.py phase2`.
- `noise_rep.py` ten new draws of the noise defense (`noise_repeat.json`).
- `*_paper.json` runs on the same private samples as the paper (`*_paper_equal_time.json`: as long as Algorithm 1); the other files use new draws. Several files are short trials: see `seconds`.

Versions: Python 3.12.3, NumPy 2.5.2, SciPy 1.18.1, PyTorch 2.14.0 (CPU), torchvision 0.29.0.
