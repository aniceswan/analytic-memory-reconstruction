# Control runs: tolerance, rounding, or solver?

Runs of 22 December 2026 on one laptop (NumPy 2.5.2, SciPy 1.18.1). They explain why the peeling attack without whitening
needs a tighter cap here than on Kaggle, and where whitening is needed. The scripts expect the modules of `../..` on
the path and the arrays written by `mk.py` and `mem.py`; `y.npy` holds the Fashion-MNIST training labels.

| File | What it is |
|---|---|
| `mk.py` | redraws backbone, buffer and private images for one seed |
| `mem.py`, `par.py` | build the two memories; attack them (`plain`, `highs`, `white`, `whiten` = whitened with known n) |
| `t.py` | both steps in one, used for the `o_*` runs |
| `span.py`, `amp.py` | off-span residual of the true samples; size of the amplification factor |
| `o_*.txt` | runs of `t.py`: `highs` = simplex solver, `plain` = fast variant, `white*` = whitened, `f101` to `f103` = new phases |
| `p_*.txt` | tolerance sweep without whitening: memory, mode, cap, seed. `t1`, `t2`, `t4` = BLAS threads when the memory was built |
| `s_*.txt` | the sequential code of the paper on the same memories, stopped early: a few samples only, no result |
| `par32.py`, `float32_*.json` | the whitened attack when both inverses are stored in float32: 192 to 200 of 200, 0 wrong (`known` = n given: 171 and 176) |
