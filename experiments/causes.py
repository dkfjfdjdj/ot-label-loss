"""Cause checks for the 2-D results of explore.py (K classes on the 8-mode ring).

prior  Is the label leak of class-blind OT caused by the mismatch between the noise the model
       saw for each class in training (skewed by the coupling) and the N(0, I) noise it gets at
       sampling time? Intervention: sample the same trained model from
         normal   x0 ~ N(0, I)                                  (standard sampling)
         skewed   x0 ~ noise the coupling pairs with class c     (training-time prior)
         swapped  x0 ~ noise the coupling pairs with the next class on the ring, c + 1
       If the mismatch is the cause, "skewed" returns the leak to the label noise rho, and
       "swapped" shows whether the model follows the noise or the label.

kl     Class-wise OT has a higher KL with larger OT blocks. Split the KL into the part from
       samples where the target has no mass ("stray"), and the rest; compare the mode weights;
       and check whether 1000 Euler steps instead of 100 remove it.

width  Does a wider network remove that KL cost? Class-wise OT and independent coupling at
       hidden widths 64, 256 and 1024; also measures how far the modes stretch along the ring.

Usage: python experiments/causes.py --parts prior kl width
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import explore
from explore import BATCH, EDGES, MODES, N_EVAL, N_MODES, SEEDS, SIGMA, Target, couple, train

OUT = Path(__file__).parent.parent / "results"


@torch.no_grad()
def euler(net, x0, c, nfe=100):
    x = torch.as_tensor(x0, dtype=torch.float32)
    cc = torch.full((len(x),), c, dtype=torch.long)
    for i in range(nfe):
        x = x + net(x, torch.full((len(x), 1), i / nfe), cc) / nfe
    return x.numpy()


def coupled_pairs(target, mode, block, n_batches, rng):
    """Noise, data and labels as the coupling pairs them in training."""
    x0s, x1s, cs = [], [], []
    for _ in range(n_batches):
        x1, c = target.sample(BATCH, rng)
        x0s.append(couple(rng.standard_normal((BATCH, 2)).astype(np.float32), x1, c, mode, block, target.k))
        x1s.append(x1)
        cs.append(c)
    return np.concatenate(x0s), np.concatenate(x1s), np.concatenate(cs)


def part_prior():
    rows = []
    settings = [(2, 0.1, "ot", b) for b in (16, 64, 256)] + [(8, 0.1, "ot", 256), (2, 0.1, "independent", 256)]
    for k, rho, mode, block in settings:
        target = Target(k, rho)
        for seed in SEEDS:
            net = train(k, rho, mode, block, seed)
            rng = np.random.default_rng(5000 + seed)
            # the independent model is fed the noise skewed by class-blind OT (control)
            x0, _, c = coupled_pairs(target, "ot", block, 2 * k * N_EVAL // BATCH, rng)
            res = {"normal": [], "skewed": [], "swapped": []}
            for cls in range(k):
                own, other = x0[c == cls][:N_EVAL], x0[c == (cls + 1) % k][:N_EVAL]
                res["normal"].append(target.metrics(euler(net, rng.standard_normal((N_EVAL, 2)), cls), cls))
                res["skewed"].append(target.metrics(euler(net, own, cls), cls))
                res["swapped"].append(target.metrics(euler(net, other, cls), cls))
            row = dict(k=k, rho=rho, mode=mode, block=block, seed=seed)
            for name, per_c in res.items():
                row[name] = {m: float(np.mean([p[m] for p in per_c])) for m in per_c[0]}
            rows.append(row)
            print(f"K{k} {mode:11s} block {block:3d} seed {seed}: leak normal {row['normal']['leak']:.3f}  "
                  f"skewed {row['skewed']['leak']:.3f}  swapped {row['swapped']['leak']:.3f}  (label noise {rho}) | "
                  f"KL normal {row['normal']['kl']:.3f}  skewed {row['skewed']['kl']:.3f}", flush=True)
    return rows


def kl_parts(target, x, c):
    xc = np.clip(np.nan_to_num(x, nan=5.0, posinf=5.0, neginf=-5.0), -5 + 1e-6, 5 - 1e-6)
    h, _, _ = np.histogram2d(xc[:, 0], xc[:, 1], bins=[EDGES, EDGES])
    p, ps = h / h.sum(), target.p_star[c]
    term = np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / ps), 0.0)
    stray = ps < 1e-6                                             # cells where the target has no mass
    d = np.linalg.norm(x[:, None] - MODES[None], axis=-1)
    on = d.min(1) <= 4 * SIGMA
    w_hat = np.bincount(d.argmin(1)[on], minlength=N_MODES) / on.sum()
    w = target.w[c]
    return dict(kl=float(term.sum()), kl_stray=float(term[stray].sum()), kl_rest=float(term[~stray].sum()),
                stray_mass=float(p[stray].sum()),
                kl_weights=float(np.sum(w_hat[w_hat > 0] * np.log(w_hat[w_hat > 0] / w[w_hat > 0]))))


def part_kl():
    rows, keep = [], {}
    target = Target(2, 0.1)
    rng = np.random.default_rng(0)
    exact = [kl_parts(target, target.sample(N_EVAL, rng, c)[0], c) for c in range(2)]
    rows.append(dict(mode="exact samples", block=0, seed=0, nfe=0, **{m: float(np.mean([e[m] for e in exact])) for m in exact[0]}))
    print("exact samples: " + "  ".join(f"{m} {v:.4f}" for m, v in rows[0].items() if isinstance(v, float)), flush=True)
    for mode, block in (("independent", 256), ("classwise", 16), ("classwise", 64), ("classwise", 256)):
        for seed in SEEDS:
            net = train(2, 0.1, mode, block, seed)
            for nfe in (100, 1000):
                per_c = []
                for c in range(2):
                    x0 = torch.randn(N_EVAL, 2, generator=torch.Generator().manual_seed(1000 + seed))
                    x = euler(net, x0, c, nfe)
                    per_c.append(kl_parts(target, x, c))
                    if seed == 0 and nfe == 100:
                        keep[f"{mode}{block}_c{c}"] = x
                row = dict(mode=mode, block=block, seed=seed, nfe=nfe, **{m: float(np.mean([p[m] for p in per_c])) for m in per_c[0]})
                rows.append(row)
                print(f"{mode:11s} block {block:3d} seed {seed} NFE {nfe:4d}: KL {row['kl']:.3f} = stray {row['kl_stray']:.3f} "
                      f"+ rest {row['kl_rest']:.3f} | stray mass {row['stray_mass']:.4f}  mode-weight KL {row['kl_weights']:.4f}",
                      flush=True)
    np.savez(OUT / "causes_kl_samples.npz", **keep)
    return rows


def mode_shape(target, x, c):
    """Spread of the generated modes along the ring (towards the neighbouring modes) and across it."""
    d = np.linalg.norm(x[:, None] - MODES[None], axis=-1)
    near, on = d.argmin(1), d.min(1) <= 4 * SIGMA
    tang, rad, n = 0.0, 0.0, 0
    for j in np.where(target.block == c)[0]:
        p = x[on & (near == j)] - MODES[j]
        u = MODES[j] / np.linalg.norm(MODES[j])
        tang += len(p) * (p @ np.array([-u[1], u[0]])).std()
        rad += len(p) * (p @ u).std()
        n += len(p)
    return dict(tangential_std=float(tang / n), radial_std=float(rad / n))


def part_width():
    """If the KL cost of class-wise OT comes from the network smoothing a sharp noise-to-mode map,
    a wider network should shrink it (and a narrower one enlarge it); independent coupling is the control."""
    rows = []
    target = Target(2, 0.1)
    for mode in ("classwise", "independent"):
        for width in (64, 256, 1024):
            for seed in SEEDS:
                net = train(2, 0.1, mode, 256, seed, width)
                per_c = []
                for c in range(2):
                    x0 = torch.randn(N_EVAL, 2, generator=torch.Generator().manual_seed(1000 + seed))
                    x = euler(net, x0, c)
                    per_c.append({**kl_parts(target, x, c), **mode_shape(target, x, c)})
                row = dict(mode=mode, width=width, seed=seed, **{m: float(np.mean([p[m] for p in per_c])) for m in per_c[0]})
                rows.append(row)
                print(f"{mode:11s} width {width:4d} seed {seed}: KL {row['kl']:.3f}  tangential std {row['tangential_std']:.3f}  "
                      f"radial std {row['radial_std']:.3f}  (true 0.300)", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["prior", "kl", "width"])
    ap.add_argument("--steps", type=int, default=explore.STEPS)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    explore.STEPS = args.steps
    torch.set_num_threads(args.threads)
    path = OUT / ("causes.json" if args.steps == 5000 else f"causes_{args.steps}steps.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    for part in args.parts:
        res[part] = {"prior": part_prior, "kl": part_kl, "width": part_width}[part]()
        path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path}")
