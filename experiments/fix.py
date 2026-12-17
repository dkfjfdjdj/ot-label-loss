"""Can the label leak of class-blind OT be removed at sampling time, without retraining?

The cause checks (causes.py) show the leak comes from sampling with N(0, I) noise while the
model was trained, for each class, on noise skewed by the coupling. So keep the class-blind OT
model and change only the sampling noise:
  normal   x0 ~ N(0, I)                                           (standard; leaks)
  coupled  x0 = noise that a fresh OT problem pairs with class c    (needs training data)
  gauss    x0 ~ N(mu_c, Sigma_c), a Gaussian fitted to that noise   (needs only 2 moments per class)
compared with independent coupling and class-wise OT (both sampled from N(0, I)).

Usage: python experiments/fix.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import explore
from causes import coupled_pairs, euler
from explore import BATCH, N_EVAL, NFES, SEEDS, Target, train

OUT = Path(__file__).parent.parent / "results"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=explore.STEPS)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 8])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    explore.STEPS = args.steps
    torch.set_num_threads(args.threads)
    path = OUT / ("fix.json" if args.steps == 5000 else f"fix_{args.steps}steps.json")
    rows = json.loads(path.read_text()) if path.exists() else []
    rho, block = 0.1, BATCH
    for k in args.ks:
        target = Target(k, rho)
        for seed in SEEDS:
            if any(r["k"] == k and r["seed"] == seed for r in rows):
                continue
            rng = np.random.default_rng(7000 + seed)
            x0c, _, cc = coupled_pairs(target, "ot", block, 2 * k * N_EVAL // BATCH, rng)
            normal = rng.standard_normal((N_EVAL, 2))
            new = []
            for mode in ("independent", "classwise", "ot"):
                net = train(k, rho, mode, block, seed)
                noises = {"normal": lambda c: normal}
                if mode == "ot":
                    noises["coupled"] = lambda c: x0c[cc == c][:N_EVAL]
                    noises["gauss"] = lambda c: rng.multivariate_normal(x0c[cc == c].mean(0), np.cov(x0c[cc == c].T), N_EVAL)
                for name, noise in noises.items():
                    for nfe in NFES:
                        per_c = [target.metrics(euler(net, noise(c), c, nfe), c) for c in range(k)]
                        new.append(dict(k=k, seed=seed, mode=mode, noise=name, nfe=nfe,
                                        **{m: float(np.mean([p[m] for p in per_c])) for m in per_c[0]}))
                    r = {x["nfe"]: x for x in new[-len(NFES):]}
                    print(f"K{k} seed {seed} {mode:11s} noise {name:7s}: leak {r[100]['leak']:.3f}  KL at 1 / 4 / 100 steps "
                          f"{r[1]['kl']:.3f} / {r[4]['kl']:.3f} / {r[100]['kl']:.3f}", flush=True)
            rows += new
            path.write_text(json.dumps(rows, indent=1))
    print(f"wrote {path}")
