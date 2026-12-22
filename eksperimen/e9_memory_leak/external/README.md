# External validation: STSA client uploads

STSA (Guan et al., [arXiv 2506.01327](https://arxiv.org/abs/2506.01327)) lets every client upload `G = Σ φφᵀ` with
`φ = ReLU(f·P)`: `f` is a 512-d ResNet-18 feature, `P` a random 512 × 5000 matrix shared through a seed. This folder
rebuilds that upload and runs the peeling attack on it (Section V-G of the paper).

**What is and is not reproduced.** The backbone is the public ImageNet ResNet-18, not STSA's own trained model. The
three "apple" photos are random draws from that class, because STSA does not say which three it used. The attack
recovers feature vectors; a photo is then re-identified as the nearest neighbour among all 50,000 training images.
The variant STSA-E does not upload `G` and is not tested.

| File | What it is |
|---|---|
| `feats.py` | ResNet-18 embeddings of the CIFAR-100 training images |
| `stsa_gram.py` | builds the upload and attacks it: `case n classes seed precision budget` |
| `run_stsa.sh` | the runs of the paper, plus one longer 500-photo run that the paper does not use |
| `stsa_public.py`, `feats_test.py` | the uploads of 500 and 1000 photos: fast variant, each LP started from a public CIFAR-100 test photo |
| `stsa_random.py`, `rand_*.json` | same setting with photos drawn uniformly from all 50,000, or random vectors instead of photo features (their starts are fresh draws from the same law) |
| `real_xray_feats.py`, `rand_pneu_*.json`, `rand_chest_*.json` | the same attack on 64-pixel chest X-rays (MedMNIST+), LPs started from public test X-rays |
| `real_aggregate.py`, `real_aggregate_*.json` | membership when the server sees only the sum of 1 to 20 uploads of 1000 photos |
| `real_stage.py`, `real_stage_*.json` | membership in a sum over all 5000 training photos of ten classes, tested against the test photos of the same classes |
| `real_member.py`, `real_member_*.json` | membership for altered copies: JPEG, brighter, shifted by one pixel (CIFAR-100 and X-rays) |
| `acil_official.py` | wrapper around the ACIL authors' code; prepared, not used for a reported result |
| `check_stsa.py` | recounts every result from the saved vectors |
| `stsa_*.json`, `stsa_*.npz` | results; `ids` = private photos, `found` = recovered vectors, `reid` = nearest neighbour |

## Run it

Data and weights go to `~/.local/share/algeo-audit/`:

- `cifar/cifar-100-binary/train.bin` from the [CIFAR-100 binary version](https://www.cs.toronto.edu/~kriz/cifar.html)
- `pneu/p64.npz` and `chest/chestmnist_64.npz`: `pneumoniamnist_64.npz` and `chestmnist_64.npz` from [MedMNIST+](https://zenodo.org/records/10519652) (CC BY 4.0), only for the X-ray runs
- `r18/w.pth`: torchvision's `resnet18-f37072fd.pth` (`https://download.pytorch.org/models/resnet18-f37072fd.pth`)

```bash
for i in 0 1 2 3; do python3 feats.py r18 4 $i/4; done    # embeddings
python3 feats_test.py                                     # embeddings of 2000 public test photos
bash run_stsa.sh                                          # all runs, PYTHON=... to pick an interpreter
python3 stsa_public.py 1000 10 21 f32 6 7200              # default client size, about 93 min
python3 stsa_random.py 200 1 31 f32 4 280 photo          # or gauss, unif, mixed; one to three minutes
for i in 0 1 2 3; do python3 -I real_xray_feats.py ~/.local/share/algeo-audit/pneu/p64.npz pneu $i/4 4; done   # X-ray features (chest: same call)
mkdir -p ~/.local/share/algeo-audit/controls/real         # the X-ray runs save their recovered vectors here
python3 stsa_random.py 200 1 41 f32 5 900 pneu            # X-rays, about one minute
python3 -I real_aggregate.py 5 4                          # sum of five uploads, about one minute
python3 -I real_member.py chest 1000 1 4                  # altered copies, two to three minutes
python3 check_stsa.py                                     # recount: 668 of 670 in the float32 uploads of 20 to 200
```

## Closer to real use

- **X-rays.** In the ResNet-18 features an X-ray lies nearer to its closest neighbour (median relative distance 0.38) than a
  CIFAR-100 photo does (0.55). The attack still returns every distinct image with no wrong match: four uploads of 200, two of 500, and one of 1000 (87 minutes).
  PneumoniaMNIST contains 18 byte-identical copies; identical images count as one, and two identical private images leave one
  vector scaled by √2.
- **Secure aggregation.** A sum of five uploads (5000 photos) is past the capacity of 4488, so the samples are no longer
  determined, but membership is: AUC 1.0, also against other photos of the same classes. Photos identical to a member are left out.
  The leverage score, at most 1 for a member, still separates them perfectly at six uploads and reaches an AUC of 0.94 at ten and 0.72 at twenty.
- **Altered copies**, uploads of 1000. The distance to the nearest recovered vector recognises JPEG quality 95, +5 % brightness, and a
  one-pixel shift with an AUC of at least 0.998, and JPEG quality 75 with 0.92 to 0.95. The span test alone drops to 0.68–0.85
  at JPEG quality 75. `real_member.py` uses the true vectors for the first score, which the attack recovers to about 10⁻⁵ at this size;
  the rows for n ≥ 3000 are therefore a reference, not an attack result.
