"""Does the label collapse seen in 2-D also appear on images?

Class-conditional flow matching on MNIST (32x32) with three couplings:
independent, class-blind minibatch OT, class-wise minibatch OT.
A separately trained digit classifier measures whether a sample generated for class c
is actually a c ("label accuracy"). If the model ignored the label, accuracy would be 10%.

Usage
  python experiments/mnist.py
  python experiments/mnist.py --steps 10 --device cpu --per_class 4    # quick check
"""
import argparse
import copy
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from diffusers import UNet2DModel
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).parent.parent / "results"
MNIST_NPZ = Path(__file__).parent.parent / "data" / "mnist.npz"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist():
    """Train and test images as (n, 1, 32, 32) tensors in [-1, 1]; downloads MNIST (11 MB) on first use."""
    if not MNIST_NPZ.exists():
        MNIST_NPZ.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MNIST_URL, MNIST_NPZ)
    d = np.load(MNIST_NPZ)

    def prep(x):
        x = torch.from_numpy(x).float() / 127.5 - 1.0
        return torch.nn.functional.pad(x, (2, 2, 2, 2), value=-1.0).unsqueeze(1)

    return prep(d["x_train"]), prep(d["x_test"])


def make_model():
    return UNet2DModel(
        sample_size=32, in_channels=1, out_channels=1, layers_per_block=1,
        block_out_channels=(32, 64, 64), num_class_embeds=10,
        down_block_types=("DownBlock2D",) * 3, up_block_types=("UpBlock2D",) * 3,
    )


def train_classifier(x, y, x_test, y_test, dev):
    torch.manual_seed(0)
    clf = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for _ in range(3):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            idx = perm[i:i + 256]
            loss = nn.functional.cross_entropy(clf(x[idx].to(dev)), y[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        acc = np.mean([(clf(x_test[i:i + 1000].to(dev)).argmax(1).cpu() == y_test[i:i + 1000]).float().mean().item()
                       for i in range(0, len(x_test), 1000)])
    return clf, float(acc)


def couple(x0, x1, c, mode):
    """Permutation p such that x0[p[i]] is paired with (x1[i], c[i])."""
    n = len(x0)
    if mode == "independent":
        return torch.arange(n)
    cost = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2).cpu().numpy()  # rows x0, cols x1
    perm = np.empty(n, dtype=np.int64)
    groups = [np.arange(n)] if mode == "ot" else [np.where(c.cpu().numpy() == k)[0] for k in range(10)]
    for g in groups:
        if len(g):
            row, col = linear_sum_assignment(cost[np.ix_(g, g)])
            perm[g[col]] = g[row]
    return torch.from_numpy(perm)


def train(mode, x, y, steps, batch, lr, seed, dev, pool=None):
    """pool = number of samples per OT problem. The SGD batch stays `batch`:
    pool > batch solves OT on a larger pool and trains on a random subset of the pairs,
    pool < batch solves OT inside chunks of the batch."""
    pool = pool or batch
    torch.manual_seed(seed)
    net = make_model().to(dev)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        n = max(pool, batch)
        idx = torch.randint(0, len(x), (n,), generator=g)
        x1, c = x[idx].to(dev), y[idx].to(dev)
        x0 = torch.randn(x1.shape, generator=g).to(dev)
        if pool >= batch:
            x0 = x0[couple(x0, x1, c, mode).to(dev)]
            keep = torch.randperm(n, generator=g)[:batch].to(dev)
            x0, x1, c = x0[keep], x1[keep], c[keep]
        else:
            x0 = torch.cat([x0[s:s + pool][couple(x0[s:s + pool], x1[s:s + pool], c[s:s + pool], mode).to(dev)]
                            for s in range(0, batch, pool)])
        t = torch.rand(batch, generator=g).to(dev)
        tt = t.view(-1, 1, 1, 1)
        v = net((1 - tt) * x0 + tt * x1, t * 1000, class_labels=c).sample
        loss = ((v - (x1 - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), net.parameters()):
                p_ema.lerp_(p, 1 - decay)
    return ema.eval()


@torch.no_grad()
def generate(net, per_class, nfe, seed, dev):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(10).repeat_interleave(per_class).to(dev)
    x0 = torch.randn(len(c), 1, 32, 32, generator=g).to(dev)
    x, sq = x0.clone(), []
    for i in range(nfe):
        t = torch.full((len(c),), i / nfe, device=dev)
        v = net(x, t * 1000, class_labels=c).sample
        sq.append(v)
        x = x + v / nfe
    straight = float(torch.stack([((v - (x - x0)) ** 2).flatten(1).mean(1) for v in sq]).mean())
    return x, c, straight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["independent", "ot", "classwise"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--per_class", type=int, default=100)
    ap.add_argument("--nfes", type=int, nargs="+", default=[1, 4, 50])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pools", type=int, nargs="+", default=[None], help="samples per OT problem (default: batch)")
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. _pool")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dev = args.device

    x_train, x_test = load_mnist()
    d = np.load(MNIST_NPZ)
    y_train, y_test = torch.from_numpy(d["y_train"]).long(), torch.from_numpy(d["y_test"]).long()
    clf, clf_acc = train_classifier(x_train, y_train, x_test, y_test, dev)
    print(f"classifier test accuracy {clf_acc:.4f}", flush=True)

    rows, grids = [], {}
    for mode in args.modes:
      for pool in args.pools:
        for seed in args.seeds:
            t0 = time.time()
            net = train(mode, x_train, y_train, args.steps, args.batch, args.lr, seed, dev, pool)
            train_min = (time.time() - t0) / 60
            for nfe in args.nfes:
                x, c, straight = generate(net, args.per_class, nfe, 1000 + seed, dev)
                pred = clf(x.clamp(-1, 1)).argmax(1)
                acc = (pred == c).float().mean().item()
                rows.append(dict(mode=mode, seed=seed, nfe=nfe, pool=pool or args.batch, label_acc=acc,
                                 straightness=straight, train_min=train_min))
                print(f"{mode:12s} pool {pool or args.batch:4d} seed {seed} NFE {nfe:3d}: label accuracy {acc:.3f}  "
                      f"straightness {straight:.4f}  (train {train_min:.1f} min)", flush=True)
                if nfe == max(args.nfes) and seed == args.seeds[0]:
                    grids[f"{mode}{'' if pool is None else pool}"] = \
                        x.view(10, args.per_class, 32, 32)[:, :8].cpu().numpy()
            (OUT / f"mnist{args.tag}.json").write_text(json.dumps(
                dict(config=vars(args), classifier_acc=clf_acc, rows=rows), indent=1))
    np.savez(OUT / f"mnist_grids{args.tag}.npz", **grids)
    print(f"wrote {OUT / f'mnist{args.tag}.json'}")


if __name__ == "__main__":
    main()
