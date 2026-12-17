"""Is the label error of class-blind OT on MNIST caused by the noise the model is given?

Intervention on the sampling noise of one trained model (50 Euler steps, 100 samples per class):
  normal    x0 ~ N(0, I)                                         (standard sampling)
  skewed    x0 = noise that the coupling pairs with an image of the requested class
  swapped   x0 = noise that the coupling pairs with an image of class a, requested class b != a
For "swapped" two accuracies are reported: how often the sample is the requested class b
("follows the label") and how often it is the class a its noise was paired with ("follows the noise").

Usage: python experiments/mnist_prior.py --seeds 0 1 2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mnist import MNIST_NPZ, couple, load_mnist, train, train_classifier

OUT = Path(__file__).parent.parent / "results"


def coupled_noise(x, y, mode, pool, per_class, seed, dev):
    """per_class noises for each class, taken from fresh OT problems of `pool` samples."""
    g = torch.Generator().manual_seed(seed)
    got = {k: [] for k in range(10)}
    while min(sum(len(v) for v in got[k]) for k in range(10)) < per_class:
        idx = torch.randint(0, len(x), (pool,), generator=g)
        x1, c = x[idx].to(dev), y[idx].to(dev)
        x0 = torch.randn(x1.shape, generator=g).to(dev)
        x0 = x0[couple(x0, x1, c, mode).to(dev)]
        for k in range(10):
            got[k].append(x0[c == k])
    return torch.cat([torch.cat(got[k])[:per_class] for k in range(10)])   # ordered by class


@torch.no_grad()
def sample(net, x0, c, nfe=50):
    x = x0.clone()
    for i in range(nfe):
        t = torch.full((len(c),), i / nfe, device=x.device)
        x = x + net(x, t * 1000, class_labels=c).sample / nfe
    return x.clamp(-1, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--settings", nargs="+", default=["ot:512", "independent:128"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--per_class", type=int, default=100)
    args = ap.parse_args()
    dev = "cuda"
    x_train, x_test = load_mnist()
    d = np.load(MNIST_NPZ)
    y_train, y_test = torch.from_numpy(d["y_train"]).long(), torch.from_numpy(d["y_test"]).long()
    clf, clf_acc = train_classifier(x_train, y_train, x_test, y_test, dev)
    print(f"classifier test accuracy {clf_acc:.4f}", flush=True)
    path = OUT / "mnist_prior.json"
    rows = json.loads(path.read_text())["rows"] if path.exists() else []
    n = args.per_class
    for setting in args.settings:
        mode, pool = setting.split(":")[0], int(setting.split(":")[1])
        for seed in args.seeds:
            if any(r["mode"] == mode and r["pool"] == pool and r["seed"] == seed for r in rows):
                continue
            t0 = time.time()
            net = train(mode, x_train, y_train, args.steps, 128, 5e-4, seed, dev, pool)
            c = torch.arange(10).repeat_interleave(n).to(dev)
            g = torch.Generator().manual_seed(1000 + seed)
            normal = torch.randn(len(c), 1, 32, 32, generator=g).to(dev)
            # the independent model is fed noise skewed by class-blind OT over 512 samples (control)
            skewed = coupled_noise(x_train, y_train, "ot", pool if mode == "ot" else 512, n, 2000 + seed, dev)
            other = (c + torch.randint(1, 10, (len(c),), generator=g).to(dev)) % 10
            acc = lambda x0, lab, ref: (clf(sample(net, x0, lab)).argmax(1) == ref).float().mean().item()
            row = dict(mode=mode, pool=pool, seed=seed, normal=acc(normal, c, c), skewed=acc(skewed, c, c),
                       swapped_label=acc(skewed, other, other), swapped_noise=acc(skewed, other, c),
                       minutes=(time.time() - t0) / 60)
            rows.append(row)
            path.write_text(json.dumps(dict(classifier_acc=clf_acc, rows=rows), indent=1))
            print(f"{mode:11s} pool {pool:3d} seed {seed}: normal {row['normal']:.3f}  skewed {row['skewed']:.3f}  "
                  f"swapped: follows label {row['swapped_label']:.3f}, follows noise {row['swapped_noise']:.3f}  "
                  f"({row['minutes']:.1f} min)", flush=True)
