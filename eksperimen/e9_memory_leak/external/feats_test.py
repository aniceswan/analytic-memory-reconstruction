"""ResNet-18 embeddings of the CIFAR-100 TEST images (every fifth, 2,000 in all): the public photos of stsa_public.py."""
import numpy as np, torch
from feats import cifar100, backbone, prep, B
torch.set_num_threads(4); X, _ = cifar100("test"); net = backbone("r18"); out = []
with torch.no_grad():
    for b in np.array_split(np.arange(0, len(X), 5), 16): out.append(net(prep(torch.from_numpy(X[b]), "r18")).numpy())
np.save(f"{B}/emb_r18_test.npy", np.concatenate(out)); print("test embeddings", sum(map(len, out)))
