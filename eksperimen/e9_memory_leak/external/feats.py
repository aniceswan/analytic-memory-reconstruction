"""Embeddings of all 50,000 CIFAR-100 training images from two public, frozen backbones that never saw CIFAR-100.
   r32: CIFAR-10 ResNet-32 (64-d, the ACIL backbone type); r18: ImageNet ResNet-18 at 224 px (512-d, the STSA backbone)."""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
B = os.path.expanduser("~/.local/share/algeo-audit")

def cifar100(split="train"):
    n = 50000 if split == "train" else 10000
    a = np.fromfile(f"{B}/cifar/cifar-100-binary/{split}.bin", np.uint8).reshape(n, 3074)
    return a[:, 2:].reshape(n, 3, 32, 32), a[:, 1].astype(int)

class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.conv1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.bn1 = nn.BatchNorm2d(o)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.bn2 = nn.BatchNorm2d(o)
        s.downsample = nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o)) if st != 1 or i != o else None
    def forward(s, x):
        y = s.bn2(s.conv2(F.relu(s.bn1(s.conv1(x)))))
        return F.relu(y + (x if s.downsample is None else s.downsample(x)))

class Net(nn.Module):
    def __init__(s, widths, n, big, classes):
        super().__init__()
        s.big, s.k = big, len(widths)
        s.conv1 = nn.Conv2d(3, widths[0], 7, 2, 3, bias=False) if big else nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        s.bn1 = nn.BatchNorm2d(widths[0]); i = widths[0]
        for l, w in enumerate(widths):
            setattr(s, f"layer{l+1}", nn.Sequential(*[Block(i if b == 0 else w, w, 2 if b == 0 and l > 0 else 1) for b in range(n)])); i = w
        s.fc = nn.Linear(i, classes)
    def forward(s, x):
        x = F.relu(s.bn1(s.conv1(x)))
        if s.big: x = F.max_pool2d(x, 3, 2, 1)
        for l in range(s.k): x = getattr(s, f"layer{l+1}")(x)
        return x.mean((2, 3))

def backbone(which):
    net = Net([16, 32, 64], 5, False, 10) if which == "r32" else Net([64, 128, 256, 512], 2, True, 1000)
    f = f"{B}/r32/w.pt" if which == "r32" else f"{B}/r18/w.pth"
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)); return net.eval()

def prep(x, which):
    x = x.float() / 255
    m, s = ([.4914, .4822, .4465], [.2023, .1994, .2010]) if which == "r32" else ([.485, .456, .406], [.229, .224, .225])
    if which == "r18": x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return (x - torch.tensor(m)[None, :, None, None]) / torch.tensor(s)[None, :, None, None]

if __name__ == "__main__":
    which, th = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(th)
    X, y = cifar100(); net = backbone(which); out = []
    # optional shard i/k
    i, k = (int(v) for v in sys.argv[3].split("/")) if len(sys.argv) > 3 else (0, 1)
    ids = np.array_split(np.arange(len(X)), k)[i]
    with torch.no_grad():
        for b in np.array_split(ids, max(1, len(ids) // 128)):
            out.append(net(prep(torch.from_numpy(X[b]), which)).numpy())
    np.save(f"{B}/emb_{which}_{i}.npy", np.concatenate(out)); print(which, i, "done")
