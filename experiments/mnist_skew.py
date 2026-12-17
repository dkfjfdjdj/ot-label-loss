"""How strongly does the coupling tie the noise to the class on MNIST?

For each coupling, pair noise with MNIST images, then train a classifier to predict the
image's class from the paired NOISE alone. Under an unskewed prior this is impossible
(10% accuracy). Cheng & Schwing (ICCV 2025, Table A3) report this probe for CIFAR-10 at one
OT batch size; here it is run against the number of samples per OT problem, to compare with
the label accuracy of the generated samples (results/mnist*.json).

Usage: python experiments/mnist_skew.py
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mnist import MNIST_NPZ, couple, load_mnist

OUT = Path(__file__).parent.parent / "results"


def coupled_noise(x, y, mode, pool, seed, dev):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    noise, labels = [], []
    for s in range(0, len(x) - pool + 1, pool):
        idx = perm[s:s + pool]
        x1, c = x[idx].to(dev), y[idx].to(dev)
        x0 = torch.randn(x1.shape, generator=g).to(dev)
        noise.append(x0[couple(x0, x1, c, mode).to(dev)].flatten(1).cpu())
        labels.append(c.cpu())
    return torch.cat(noise), torch.cat(labels)


def probe(noise, labels, seed, dev, epochs=30):
    torch.manual_seed(seed)
    n_test = len(noise) // 6
    xtr, ytr, xte, yte = noise[n_test:].to(dev), labels[n_test:].to(dev), noise[:n_test].to(dev), labels[:n_test].to(dev)
    clf = nn.Sequential(nn.Linear(noise.shape[1], 512), nn.ReLU(), nn.Linear(512, 10)).to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    best = 0.0
    for _ in range(epochs):
        p = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), 256):
            loss = nn.functional.cross_entropy(clf(xtr[p[i:i + 256]]), ytr[p[i:i + 256]])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            best = max(best, (clf(xte).argmax(1) == yte).float().mean().item())
    return best  # best held-out epoch: an upper estimate of what a probe can read off


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, _ = load_mnist()
    y = torch.from_numpy(np.load(MNIST_NPZ)["y_train"]).long()
    rows = []
    for mode, pools in (("independent", [128]), ("ot", [32, 128, 512]), ("classwise", [128, 512])):
        for pool in pools:
            accs = [probe(*coupled_noise(x, y, mode, pool, seed, dev), seed, dev) for seed in (0, 1, 2)]
            rows.append(dict(mode=mode, pool=pool, acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs))))
            print(f"{mode:12s} pool {pool:4d}: class predicted from noise {100 * np.mean(accs):.1f} +- "
                  f"{100 * np.std(accs):.1f} %  (chance 10%)", flush=True)
    (OUT / "mnist_skew.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {OUT / 'mnist_skew.json'}")
