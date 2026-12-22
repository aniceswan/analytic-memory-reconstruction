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
| `acil_official.py` | wrapper around the ACIL authors' code; prepared, not used for a reported result |
| `check_stsa.py` | recounts every result from the saved vectors |
| `stsa_*.json`, `stsa_*.npz` | results; `ids` = private photos, `found` = recovered vectors, `reid` = nearest neighbour |

## Run it

Data and weights go to `~/.local/share/algeo-audit/`:

- `cifar/cifar-100-binary/train.bin` from the [CIFAR-100 binary version](https://www.cs.toronto.edu/~kriz/cifar.html)
- `r18/w.pth`: torchvision's `resnet18-f37072fd.pth` (`https://download.pytorch.org/models/resnet18-f37072fd.pth`)

```bash
for i in 0 1 2 3; do python3 feats.py r18 4 $i/4; done    # embeddings
python3 feats_test.py                                     # embeddings of 2000 public test photos
bash run_stsa.sh                                          # all runs, PYTHON=... to pick an interpreter
python3 stsa_public.py 1000 10 21 f32 6 7200              # default client size, about 93 min
python3 stsa_random.py 200 1 31 f32 4 280 photo          # or gauss, unif, mixed; one to three minutes
python3 check_stsa.py                                     # recount: 668 of 670 in the float32 uploads of 20 to 200
```
