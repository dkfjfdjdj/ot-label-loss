"""How much label does class-blind OT lose on a 2-D target whose exact answer is known?

Target: 8 Gaussian modes on a ring, split into K contiguous blocks ("base classes").
Label noise rho: the class label equals the base class with prob. 1 - rho, otherwise a
different class chosen uniformly. So rho controls how strongly the class depends on
position; for K = 2, rho = 0.5 makes the class independent of x.

Three sweeps
  A  label noise rho         : when does class-blind OT hurt, and by how much?
  B  OT block size           : how exact the minibatch OT is (block 1 = independent)
  C  number of classes K     : does class-wise OT lose its benefit as classes get small?

"leak" in the result file is the wrong-class mass of the report: the fraction of samples whose
nearest mode belongs to another class. The truth is rho; a model that ignores the label gives 1 - 1/K.

Usage: python experiments/explore.py     (resumes from results/explore.json)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).parent.parent / "results"
R, SIGMA, N_MODES = 3.0, 0.3, 8
ANGLES = (np.arange(N_MODES) + 0.5) * (2 * math.pi / N_MODES)
MODES = np.stack([R * np.cos(ANGLES), R * np.sin(ANGLES)], 1)
EDGES = np.linspace(-5.0, 5.0, 41)
STEPS, BATCH, LR, N_EVAL, NFES, SEEDS = 5000, 256, 1e-3, 20000, [1, 4, 100], [0, 1, 2]


class Target:
    def __init__(self, k, rho):
        self.k, self.rho, m = k, rho, N_MODES // k
        self.block = np.arange(N_MODES) // m                      # base class of each mode
        w = np.arange(m, 0, -1) / np.arange(m, 0, -1).sum()       # unequal weights inside a block
        self.p_mode_given_base = np.zeros((k, N_MODES))
        for b in range(k):
            self.p_mode_given_base[b, self.block == b] = w
        # p(base | label): rho spread over the other classes (uniform class prior, symmetric noise)
        self.p_base_given_c = np.full((k, k), rho / max(k - 1, 1))
        np.fill_diagonal(self.p_base_given_c, 1 - rho)
        self.w = self.p_base_given_c @ self.p_mode_given_base     # (k, 8): mode weights of p(x | c)
        cdf = lambda z: 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
        cell = [np.outer(np.diff(cdf((EDGES - mu[0]) / SIGMA)), np.diff(cdf((EDGES - mu[1]) / SIGMA)))
                for mu in MODES]
        self.p_star = [np.clip(sum(self.w[c, j] * cell[j] for j in range(N_MODES)), 1e-12, None)
                       for c in range(k)]

    def sample(self, n, rng, c=None):
        cls = rng.integers(0, self.k, n) if c is None else np.full(n, c)
        u = rng.random(n)
        cum = np.cumsum(self.w, 1)[cls]                           # (n, 8)
        mode = (u[:, None] > cum).sum(1).clip(max=N_MODES - 1)
        x = MODES[mode] + SIGMA * rng.standard_normal((n, 2))
        return x.astype(np.float32), cls.astype(np.int64)

    def metrics(self, x, c):
        x = np.nan_to_num(x, nan=5.0, posinf=5.0, neginf=-5.0)
        xc = np.clip(x, -5 + 1e-6, 5 - 1e-6)
        h, _, _ = np.histogram2d(xc[:, 0], xc[:, 1], bins=[EDGES, EDGES])
        p_hat = h / h.sum()
        nz = p_hat > 0
        kl = float(np.sum(p_hat[nz] * np.log(p_hat[nz] / self.p_star[c][nz])))
        d = np.linalg.norm(x[:, None, :] - MODES[None], axis=-1)
        nearest, dist = d.argmin(1), d.min(1)
        return dict(kl=kl, off_mode=float((dist > 4 * SIGMA).mean()),
                    leak=float((self.block[nearest] != c).mean()))


class VelocityNet(nn.Module):
    def __init__(self, k, width=256):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(3 + k, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t, c):
        return self.net(torch.cat([x, t, torch.nn.functional.one_hot(c, self.k).float()], 1))


def couple(x0, x1, c, mode, block, k):
    """Re-order x0 so that x0[i] pairs with (x1[i], c[i]). OT is solved inside blocks of `block` samples."""
    if mode == "independent":
        return x0
    out = np.empty_like(x0)
    for s in range(0, len(x0), block):
        idx = np.arange(s, min(s + block, len(x0)))
        groups = [idx] if mode == "ot" else [idx[c[idx] == j] for j in range(k)]
        for g in groups:
            if len(g) == 0:
                continue
            cost = ((x0[g][:, None, :] - x1[g][None, :, :]) ** 2).sum(-1)
            row, col = linear_sum_assignment(cost)
            out[g[col]] = x0[g[row]]
    return out


def train(k, rho, mode, block, seed, width=256):
    target = Target(k, rho)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = VelocityNet(k, width)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        x1, c = target.sample(BATCH, rng)
        x0 = couple(rng.standard_normal((BATCH, 2)).astype(np.float32), x1, c, mode, block, k)
        x0, x1, c = torch.from_numpy(x0), torch.from_numpy(x1), torch.from_numpy(c)
        t = torch.rand(BATCH, 1)
        loss = ((net((1 - t) * x0 + t * x1, t, c) - (x1 - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def run(k, rho, mode, block, seed):
    target, net = Target(k, rho), train(k, rho, mode, block, seed)
    res = {}
    with torch.no_grad():
        for nfe in NFES:
            per_c, straight = [], []
            for c in range(k):
                g = torch.Generator().manual_seed(1000 + seed)
                x0 = torch.randn(N_EVAL, 2, generator=g)
                cc = torch.full((N_EVAL,), c, dtype=torch.long)
                x, vs = x0.clone(), []
                for i in range(nfe):
                    v = net(x, torch.full((N_EVAL, 1), i / nfe), cc)
                    vs.append(v)
                    x = x + v / nfe
                per_c.append(target.metrics(x.numpy(), c))
                straight.append(float(torch.stack([((v - (x - x0)) ** 2).sum(1) for v in vs]).mean()))
            res[f"nfe{nfe}"] = {m: float(np.mean([p[m] for p in per_c])) for m in per_c[0]}
            res[f"nfe{nfe}"]["straightness"] = float(np.mean(straight))
    return res


def main():
    global STEPS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--core", action="store_true", help="only the label-noise 0.1, K = 2 settings")
    args = ap.parse_args()
    STEPS = args.steps
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    path = OUT / ("explore.json" if STEPS == 5000 else f"explore_{STEPS}steps.json")
    done = json.loads(path.read_text()) if path.exists() else {}
    jobs = []
    if args.core:
        jobs = [(2, 0.1, m, BATCH) for m in ("independent", "ot", "classwise")]
        jobs += [(2, 0.1, m, b) for m in ("ot", "classwise") for b in (16, 64)]
    else:
      jobs = default_jobs()
    run_jobs(jobs, done, path)


def default_jobs():
    jobs = []
    for rho in [0.0, 0.1, 0.25, 0.4, 0.5]:                                     # sweep A
        jobs += [(2, rho, m, BATCH) for m in ("independent", "ot", "classwise")]
    jobs += [(2, 0.05, m, BATCH) for m in ("independent", "ot", "classwise")]
    jobs += [(2, 0.1, "ot", b) for b in (4, 16, 64)]                           # sweep B
    jobs += [(2, 0.1, "classwise", b) for b in (16, 64)]
    for k in (4, 8):                                                           # sweep C
        jobs += [(k, 0.1, m, BATCH) for m in ("independent", "ot", "classwise")]
    return jobs


def run_jobs(jobs, done, path):
    for k, rho, mode, block in jobs:
        for seed in SEEDS:
            key = f"K{k}_rho{rho}_{mode}_b{block}_s{seed}"
            if key in done:
                continue
            t0 = time.time()
            done[key] = dict(k=k, rho=rho, mode=mode, block=block, seed=seed, **run(k, rho, mode, block, seed))
            path.write_text(json.dumps(done, indent=1))
            r = done[key]["nfe100"]
            print(f"{key:38s} KL {r['kl']:.3f}  leak {r['leak']:.3f}  off {r['off_mode']:.3f}  "
                  f"straight {r['straightness']:.3f}  1-step KL {done[key]['nfe1']['kl']:.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
