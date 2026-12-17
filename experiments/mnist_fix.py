"""MNIST: remove the label error of class-blind OT at sampling time, without retraining.

Models (3000 steps, SGD batch 128): independent; class-wise OT and class-blind OT over 512 samples.
Sampling noise for the class-blind OT model:
  normal   x0 ~ N(0, I)
  coupled  x0 = noise that a fresh OT problem (512 training images) pairs with the requested class
  gauss    x0 ~ N(mu_c, diag(s_c^2)), per-pixel mean and std of that noise for class c
Metrics at 1 / 4 / 50 Euler steps, 200 samples per class:
  label accuracy   fraction a separately trained classifier assigns to the requested class
  feature distance Frechet distance to the 10000 test images in the classifier's 128-d features
                   (a quality score for comparing these models with each other; not FID)
Checkpoints are saved to results/ckpt so that later evaluations need no retraining.

Usage: python experiments/mnist_fix.py --seeds 0 1 2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

from mnist import MNIST_NPZ, couple, load_mnist, make_model, train, train_classifier

OUT = Path(__file__).parent.parent / "results"


def coupled_noise(x, y, pool, per_class, seed, dev):
    g = torch.Generator().manual_seed(seed)
    got, count = {k: [] for k in range(10)}, np.zeros(10)
    while count.min() < per_class:
        idx = torch.randint(0, len(x), (pool,), generator=g)
        x1, c = x[idx].to(dev), y[idx].to(dev)
        x0 = torch.randn(x1.shape, generator=g).to(dev)
        x0 = x0[couple(x0, x1, c, "ot").to(dev)]
        for k in range(10):
            got[k].append(x0[c == k].cpu())
            count[k] += int((c == k).sum())
    return [torch.cat(got[k]) for k in range(10)]


@torch.no_grad()
def sample(net, x0, c, nfe, bs=500):
    out = []
    for s in range(0, len(c), bs):
        x, cc = x0[s:s + bs].clone(), c[s:s + bs]
        for i in range(nfe):
            x = x + net(x, torch.full((len(cc),), i / nfe, device=x.device) * 1000, class_labels=cc).sample / nfe
        out.append(x.clamp(-1, 1))
    return torch.cat(out)


@torch.no_grad()
def features(clf, x):
    return torch.cat([clf[:-1](x[i:i + 1000]) for i in range(0, len(x), 1000)]).double().cpu().numpy()


def frechet(a, b):
    mu_a, mu_b, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    covmean = linalg.sqrtm(ca @ cb).real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * covmean))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--per_class", type=int, default=200)
    ap.add_argument("--nfes", type=int, nargs="+", default=[1, 4, 50])
    args = ap.parse_args()
    dev, n, pool = "cuda", args.per_class, 512
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    x_train, x_test = load_mnist()
    d = np.load(MNIST_NPZ)
    y_train, y_test = torch.from_numpy(d["y_train"]).long(), torch.from_numpy(d["y_test"]).long()
    clf, clf_acc = train_classifier(x_train, y_train, x_test, y_test, dev)
    real = features(clf, x_test.to(dev))
    half = features(clf, x_train[:2000].to(dev))
    print(f"classifier test accuracy {clf_acc:.4f}; feature distance of 2000 real training images {frechet(half, real):.2f}",
          flush=True)
    path = OUT / ("mnist_fix.json" if args.steps == 3000 else f"mnist_fix_{args.steps}steps.json")
    rows = json.loads(path.read_text())["rows"] if path.exists() else []
    c = torch.arange(10).repeat_interleave(n).to(dev)
    for seed in args.seeds:
        for mode in ("independent", "classwise", "ot"):
            if any(r["mode"] == mode and r["seed"] == seed for r in rows):
                continue
            ckpt = OUT / "ckpt" / f"mnist_{mode}_pool{pool}_steps{args.steps}_s{seed}.pt"
            t0 = time.time()
            if ckpt.exists():
                net = make_model().to(dev)
                net.load_state_dict(torch.load(ckpt))
                net.eval()
            else:
                net = train(mode, x_train, y_train, args.steps, 128, 5e-4, seed, dev, None if mode == "independent" else pool)
                torch.save(net.state_dict(), ckpt)
            g = torch.Generator().manual_seed(1000 + seed)
            noises = {"normal": torch.randn(len(c), 1, 32, 32, generator=g)}
            if mode == "ot":
                per_c = coupled_noise(x_train, y_train, pool, 2000, 3000 + seed, dev)     # ~2000 noises per class
                noises["coupled"] = torch.cat([p[:n] for p in per_c])
                noises["gauss"] = torch.cat([p.mean(0) + p.std(0) * torch.randn(n, 1, 32, 32, generator=g) for p in per_c])
                shift = float(np.mean([p.mean(0).norm().item() for p in per_c]))
            for name, x0 in noises.items():
                for nfe in args.nfes:
                    x = sample(net, x0.to(dev), c, nfe)
                    with torch.no_grad():
                        acc = float(np.mean([(clf(x[i:i + 1000]).argmax(1) == c[i:i + 1000]).float().mean().item()
                                             for i in range(0, len(x), 1000)]))
                    rows.append(dict(mode=mode, seed=seed, noise=name, nfe=nfe, label_acc=acc,
                                     feature_distance=frechet(features(clf, x), real)))
                r = {x["nfe"]: x for x in rows[-len(args.nfes):]}
                print(f"seed {seed} {mode:11s} noise {name:7s}: " + "  ".join(
                    f"{k} steps: acc {v['label_acc']:.3f} dist {v['feature_distance']:.1f}" for k, v in r.items()), flush=True)
            if mode == "ot":
                print(f"   mean noise per class has norm {shift:.2f} (a N(0, I) sample has norm 32)", flush=True)
            path.write_text(json.dumps(dict(classifier_acc=clf_acc, rows=rows), indent=1))
            print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
