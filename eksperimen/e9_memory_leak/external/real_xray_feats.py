"""ResNet-18 embeddings of chest X-rays (MedMNIST+, 64 px, CC BY 4.0, zenodo.org/records/10519652): the candidate pool from
the training split (at most 20,000) and public start images from the test split (at most 2,000).
python3 -I real_xray_feats.py <pneumoniamnist_64.npz|chestmnist_64.npz> <name> <shard i/k> <threads>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from feats import backbone, prep, B
src, name, (i, k), th = sys.argv[1], sys.argv[2], map(int, sys.argv[3].split("/")), int(sys.argv[4]); torch.set_num_threads(th)
z = np.load(src, allow_pickle=False); r = np.random.default_rng(0); a, b = z["train_images"], z["test_images"]
ia, ib = np.sort(r.permutation(len(a))[:20000]), np.sort(r.permutation(len(b))[:2000]); X = np.concatenate([a[ia], b[ib]]); X = X[np.array_split(np.arange(len(X)), k)[i]]
net = backbone("r18"); out = []
with torch.no_grad():
    for q in np.array_split(X, max(1, len(X) // 100)): out.append(net(prep(torch.from_numpy(np.repeat(q[:, None], 3, 1)), "r18")).numpy())
np.save(f"{B}/emb_{name}_{i}.npy", np.concatenate(out)); print(name, i, "train", len(a), "pool", len(ia), "public", len(ib), "images", X.shape, flush=True)
