"""Reproduction of Table 1 (binary condition) of Cheng & Schwing, "The Curse of Conditions:
Analyzing and Improving Optimal Transport for Conditional Flow-Based Generation", ICCV 2025.

Setting, following the official script moons.py (github.com/hkchengrex/C2OT):
  source  8 Gaussians, centres at radius 5, covariance sqrt(0.1) * I
  target  two moons (torchdyn generate_moons, noise 0.2) * 3 - 1; condition = which moon, as -1 / +1
  model   input, time and condition each through a linear layer and summed, then 3 residual
          blocks (Linear 128-512, GELU, Linear 512-128) and a linear output
  train   20000 Adam steps, lr 3e-4, batch 256; OT solved on 1024 pairs, used as 4 batches
  eval    10000 samples; squared 2-Wasserstein distance to 10000 target samples (exact, POT emd2)
          after one Euler step and after an adaptive Dormand-Prince solve (rtol = atol = 1e-4)

Paper values (mean +- std, 10 seeds), Euler-1 / adaptive / NFE:
  FM    2.573 +- 0.112 / 0.059 +- 0.029 / 91.10
  OT    0.483 +- 0.059 / 0.462 +- 0.025 / 32.89
  C2OT  0.048 +- 0.010 / 0.018 +- 0.006 / 58.88

Known differences from the official code: the adaptive solver is SciPy's RK45 rather than
torchdyn's dopri5 (same method, different step controller, so NFE is not exactly comparable);
each 1024-pair OT batch is shuffled before it is split into 4 training batches.

Extra metric, not in the paper: the fraction of samples generated for one moon that lie
closer to the other moon ("wrong moon"), with the same statistic on real data for reference.

Usage: python experiments/c2ot_repro.py --seeds 0 1 2
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import ot
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).parent.parent / "results"
PAPER = {"fm": (2.573, 0.059, 91.10), "ot": (0.483, 0.462, 32.89), "c2ot": (0.048, 0.018, 58.88)}


def sample_8gaussians(n):
    c = [(1, 0), (-1, 0), (0, 1), (0, -1)] + [(a / math.sqrt(2), b / math.sqrt(2)) for a in (1, -1) for b in (1, -1)]
    centers = 5 * torch.tensor(c, dtype=torch.float32)
    noise = math.sqrt(math.sqrt(0.1)) * torch.randn(n, 2)  # covariance sqrt(0.1) * I, as in the official code
    return centers[torch.randint(0, 8, (n,))] + noise


def sample_moons(n):
    """torchdyn generate_moons(n, noise=0.2) * 3 - 1: evenly spaced angles, one uniform shift per point."""
    n_out = n // 2
    n_in = n - n_out
    a, b = np.linspace(0, np.pi, n_out), np.linspace(0, np.pi, n_in)
    x = np.vstack([np.append(np.cos(a), 1 - np.cos(b)), np.append(np.sin(a), 1 - np.sin(b) - 0.5)]).T
    x = x + np.random.rand(n, 1) * 0.2
    y = np.hstack([np.zeros(n_out), np.ones(n_in)])
    return torch.tensor(x * 3 - 1, dtype=torch.float32), torch.tensor(y * 2 - 1, dtype=torch.float32).unsqueeze(-1)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        return self.net(x) + x


class ConditionalNet(nn.Module):
    def __init__(self, dim=128, depth=3):
        super().__init__()
        self.inp, self.cond, self.time = nn.Linear(2, dim), nn.Linear(1, dim), nn.Linear(1, dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.out = nn.Linear(dim, 2)

    def forward(self, x, t, c):
        h = self.inp(x) + self.cond(c) + self.time(t)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


def plan(x0, x1, y, method):
    """Return x0 re-ordered to pair with (x1, y). ot: label-blind; c2ot: only within a label."""
    if method == "fm":
        return x0
    cost = torch.cdist(x0, x1).pow(2)
    if method == "c2ot":
        cost = cost + 1e6 * (1 - y @ y.T)
    row, col = linear_sum_assignment(cost.numpy())
    out = torch.empty_like(x0)
    out[col] = x0[row]
    return out


def train(method, seed, iters=20000, batch=256, ot_batch=1024, shuffle=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ConditionalNet()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    step = 0
    while step < iters:
        x1, y = sample_moons(ot_batch)
        x0 = plan(sample_8gaussians(ot_batch), x1, y, method)
        perm = torch.randperm(ot_batch) if shuffle else torch.arange(ot_batch)  # official code: no shuffle
        for idx in perm.split(batch):
            a, b, c = x0[idx], x1[idx], y[idx]
            t = torch.rand(len(idx), 1)
            loss = ((net(t * b + (1 - t) * a, t, c) - (b - a)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return net.eval()


@torch.no_grad()
def adaptive(net, x0, y, batch=256):
    outs, nfes = [], []
    for s in range(0, len(x0), batch):
        a, c = x0[s:s + batch], y[s:s + batch]

        def f(t, z):
            z = torch.tensor(z, dtype=torch.float32).view(-1, 2)
            return net(z, torch.full((len(z), 1), float(t)), c).double().flatten().numpy()

        sol = solve_ivp(f, (0.0, 1.0), a.double().flatten().numpy(), method="RK45", rtol=1e-4, atol=1e-4)
        outs.append(torch.tensor(sol.y[:, -1], dtype=torch.float32).view(-1, 2))
        nfes.append(sol.nfev)
    return torch.cat(outs), float(np.mean(nfes))


def w2sq(a, b):
    return float(ot.emd2([], [], ot.dist(a.double().numpy(), b.double().numpy()), numItermax=int(1e8)))


_T = np.linspace(0, np.pi, 400)
ARCS = [np.stack([np.cos(_T), np.sin(_T)], 1) * 3 - 1 + 0.3,          # moon -1, centred on the noise shift
        np.stack([1 - np.cos(_T), 0.5 - np.sin(_T)], 1) * 3 - 1 + 0.3]  # moon +1


def wrong_moon(x, y):
    x = x.numpy()
    d = np.stack([np.linalg.norm(x[:, None] - arc[None], axis=-1).min(1) for arc in ARCS], 1)
    return float((d.argmin(1) != (y.numpy().ravel() > 0)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["fm", "ot", "c2ot"])
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--n_eval", type=int, default=10000)
    ap.add_argument("--no_shuffle", action="store_true", help="split each OT batch in order, as the official code does")
    args = ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    path = OUT / "c2ot_repro.json"
    rows = json.loads(path.read_text())["rows"] if path.exists() else []
    for seed in args.seeds:
        for method in args.methods:
            if any(r["seed"] == seed and r["method"] == method and r["iters"] == args.iters
                   and r.get("shuffle", True) == (not args.no_shuffle) for r in rows):
                continue
            t0 = time.time()
            net = train(method, seed, args.iters, shuffle=not args.no_shuffle)
            torch.manual_seed(seed)
            np.random.seed(seed)
            x0, (x1, y) = sample_8gaussians(args.n_eval), sample_moons(args.n_eval)
            with torch.no_grad():
                euler1 = x0 + net(x0, torch.zeros(len(x0), 1), y)
            ada, nfe = adaptive(net, x0, y)
            rows.append(dict(method=method, seed=seed, iters=args.iters, shuffle=not args.no_shuffle, euler1=w2sq(x1, euler1),
                             adaptive=w2sq(x1, ada), nfe=nfe, wrong_euler1=wrong_moon(euler1, y),
                             wrong_adaptive=wrong_moon(ada, y), wrong_real=wrong_moon(x1, y),
                             minutes=(time.time() - t0) / 60))
            r = rows[-1]
            path.write_text(json.dumps(dict(paper=PAPER, rows=rows), indent=1))
            print(f"{method:5s} seed {seed}: Euler-1 {r['euler1']:.3f} (paper {PAPER[method][0]})  "
                  f"adaptive {r['adaptive']:.3f} (paper {PAPER[method][1]})  NFE {nfe:.1f} (paper {PAPER[method][2]})  "
                  f"wrong moon {r['wrong_adaptive']:.3f} (real {r['wrong_real']:.3f})  {r['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
