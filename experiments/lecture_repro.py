"""Reproduction of Lecture 11, Fig. 2 (couplings and straightness, no class conditioning).

64 Gaussian + 64 two-moons points. Mean squared pair length and near-meetings (pairs of
particles within 0.03 of each other at the same time) for independent pairs, minibatch OT
with B = 16, and full OT, averaged over 500 draws.
Lecture values (one draw): cost 4.81 / 0.99 / 0.75, near-meetings 27 / 12 / 3.

The lecture does not state its two-moons parameters; MOON_SCALE and MOON_NOISE below were
chosen so that the independent and full-OT costs match the lecture.

Usage: python experiments/lecture_repro.py     (writes results/lecture_repro.json)
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).parent.parent / "results"
MOON_SCALE, MOON_NOISE = 1.7, 0.05


def moons(n, rng):
    k = n // 2
    a, b = rng.uniform(0, np.pi, k), rng.uniform(0, np.pi, n - k)
    x = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1), np.stack([1 - np.cos(b), 0.5 - np.sin(b)], 1)])
    x = x + MOON_NOISE * rng.standard_normal(x.shape) - np.array([0.5, 0.25])
    rng.shuffle(x)
    return (MOON_SCALE * x).astype(np.float32)


def ot_perm(x0, x1, block):
    """x0 re-ordered so that x0[i] pairs with x1[i]; OT solved inside blocks."""
    out = np.empty_like(x0)
    for s in range(0, len(x0), block):
        a, b = x0[s:s + block], x1[s:s + block]
        row, col = linear_sum_assignment(((a[:, None] - b[None]) ** 2).sum(-1))
        out[s + col] = a[row]
    return out


# ------------------------------------------------------------------ R1 ----
def near_meetings(x0, x1, eps=0.03):
    """Pairs (i, j) whose straight-line particles come within eps at the same time."""
    d0 = x0[:, None] - x0[None]
    dd = (x1[:, None] - x1[None]) - d0
    t = np.clip(-(d0 * dd).sum(-1) / np.maximum((dd ** 2).sum(-1), 1e-12), 0, 1)
    dist = np.linalg.norm(d0 + t[..., None] * dd, axis=-1)
    return int((dist[np.triu_indices(len(x0), 1)] < eps).sum())


def r1(draws=500):
    rng = np.random.default_rng(0)
    rows = {"independent": [], "minibatch OT, B=16": [], "full OT": []}
    for _ in range(draws):
        x0, x1 = rng.standard_normal((64, 2)).astype(np.float32), moons(64, rng)
        for name, a in (("independent", x0), ("minibatch OT, B=16", ot_perm(x0, x1, 16)),
                        ("full OT", ot_perm(x0, x1, 64))):
            rows[name].append((((a - x1) ** 2).sum(1).mean(), near_meetings(a, x1)))
    lecture = {"independent": (4.81, 27), "minibatch OT, B=16": (0.99, 12), "full OT": (0.75, 3)}
    out = {}
    for name, v in rows.items():
        v = np.array(v)
        out[name] = dict(cost_mean=v[:, 0].mean(), cost_std=v[:, 0].std(), meet_mean=v[:, 1].mean(),
                         meet_std=v[:, 1].std(), lecture_cost=lecture[name][0], lecture_meet=lecture[name][1])
        print(f"R1 {name:20s} cost {v[:, 0].mean():.2f} +- {v[:, 0].std():.2f} (lecture {lecture[name][0]})   "
              f"near-meetings {v[:, 1].mean():.1f} +- {v[:, 1].std():.1f} (lecture {lecture[name][1]})", flush=True)
    return out



if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    path = OUT / "lecture_repro.json"
    path.write_text(json.dumps(dict(moon_scale=MOON_SCALE, moon_noise=MOON_NOISE, r1=r1()), indent=1, default=float))
    print(f"wrote {path}")
