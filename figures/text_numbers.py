"""Print every number that the report quotes in its text (the figures and tables come from make_figures.py).

Usage (from the repository root):  python figures/text_numbers.py
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent.parent / "results"


def load(name):
    return json.loads((OUT / name).read_text())


def ms(v, scale=1.0, digits=3):
    return f"{np.mean(v) * scale:.{digits}f} +- {np.std(v) * scale:.{digits}f}"


def head(title):
    print(f"\n== {title}")


# ---------------------------------------------------------------- Sec. 3
head("Sec. 3  Lecture 11, Fig. 2, 500 draws (results/lecture_repro.json)")
for name, r in load("lecture_repro.json")["r1"].items():
    off = [abs(r[f"{m}_mean"] - r[f"lecture_{m}"]) / r[f"{m}_std"] for m in ("cost", "meet")]
    print(f"  {name:20s} cost {r['cost_mean']:.2f} +- {r['cost_std']:.2f} (lecture {r['lecture_cost']}, {off[0]:.1f} std away)   "
          f"near-meetings {r['meet_mean']:.1f} +- {r['meet_std']:.1f} (lecture {r['lecture_meet']}, {off[1]:.1f} std away)")

head("Sec. 3 and 5  Table 1, class-blind OT after one Euler step (results/c2ot_repro.json)")
rows = [r for r in load("c2ot_repro.json")["rows"] if r["method"] == "ot" and r["iters"] == 20000]
shuffled = [r for r in rows if r.get("shuffle", True)]
print(f"  seeds 0-2, shuffled OT batch : {ms([r['euler1'] for r in shuffled if r['seed'] < 3])}")
print(f"  seeds 0-2, batch in order    : {ms([r['euler1'] for r in rows if not r.get('shuffle', True)])}")
e = [r["euler1"] for r in shuffled]
print(f"  all {len(e)} seeds, shuffled      : {ms(e)}   single seeds {min(e):.2f} to {max(e):.2f}")
print(f"  wrong moon after the adaptive solve: {ms([r['wrong_adaptive'] for r in shuffled], 100, 1)} %")

# ---------------------------------------------------------------- Sec. 4.1
runs = list(load("explore.json").values())
long_runs = list(load("explore_20000steps.json").values())


def leak(src, k, rho, mode, block):
    return [r["nfe100"]["leak"] for r in src if (r["k"], r["rho"], r["mode"], r["block"]) == (k, rho, mode, block)]


head("Sec. 4.1  wrong-class mass in 2-D, 100 Euler steps (results/explore.json)")
for b in (4, 16, 64, 256):
    print(f"  K=2 rho=0.1 class-blind OT, {b:3d} per OT problem: {ms(leak(runs, 2, 0.1, 'ot', b))}")
for k in (4, 8):
    print(f"  K={k} rho=0.1 class-blind OT, 256 per OT problem: {ms(leak(runs, k, 0.1, 'ot', 256))}")
diff = max(abs(np.mean(leak(runs, 2, 0.1, "ot", b)) - np.mean(leak(long_runs, 2, 0.1, "ot", b))) for b in (16, 64, 256))
print(f"  20000 instead of 5000 training steps: largest change {diff:.3f}  (results/explore_20000steps.json)")
settings = sorted({(r["k"], r["rho"], r["mode"], r["block"]) for r in runs})
off = max(abs(np.mean(leak(runs, *s)) - s[1]) for s in settings if s[2] == "classwise")
print(f"  class-wise OT, all settings: at most {off:.3f} from the label noise")
gap = max(abs(np.mean(leak(runs, *s)) - np.mean(leak(runs, s[0], s[1], "classwise", 256))) for s in settings if s[2] == "independent")
print(f"  independent coupling, all settings of Fig. 1 (b, c): at most {gap:.3f} from class-wise OT")

head("Sec. 2 and 4.1  MNIST label accuracy at 50 Euler steps, % (results/mnist*.json)")
acc, clf = {}, []
for name in ("mnist", "mnist_seed1", "mnist_seed2", "mnist_pool", "mnist_pool_s12", "mnist_cw512"):
    d = load(name + ".json")
    clf.append(d["classifier_acc"])
    for r in d["rows"]:
        if r["nfe"] == 50:
            acc[(r["mode"], r.get("pool", 128), r["seed"])] = r["label_acc"]
print(f"  test accuracy of the classifier: {np.mean(clf) * 100:.1f}")
for mode, pool in (("independent", 128), ("ot", 32), ("ot", 128), ("ot", 512), ("classwise", 128), ("classwise", 512)):
    v = [a for (m, p, s), a in acc.items() if (m, p) == (mode, pool)]
    print(f"  {mode:11s} {pool:3d} per OT problem: {ms(v, 100, 1)}  ({len(v)} seeds)")

head("Sec. 4.1  class predicted from the paired noise alone, % (results/mnist_skew.json)")
for r in load("mnist_skew.json"):
    print(f"  {r['mode']:11s} {r['pool']:3d} per OT problem: {r['acc_mean'] * 100:.1f}")

# ---------------------------------------------------------------- Sec. 4.2
causes = load("causes.json")
head("Sec. 4.2  noise intervention: mixture check (Table 2 for the columns)")
p = [r for r in causes["prior"] if (r["k"], r["mode"], r["block"]) == (2, "ot", 256)]
own, other, std = (np.mean([r[n]["leak"] for r in p]) for n in ("skewed", "swapped", "normal"))
print(f"  2-D  : 0.5 * {own:.3f} + 0.5 * {other:.3f} = {0.5 * own + 0.5 * other:.3f}   measured {std:.3f}")
p = [r for r in load("mnist_prior.json")["rows"] if r["mode"] == "ot"]
own, other, std = (np.mean([r[n] for r in p]) * 100 for n in ("skewed", "swapped_label", "normal"))
print(f"  MNIST: 0.1 * {own:.1f} + 0.9 * {other:.1f} = {0.1 * own + 0.9 * other:.1f} %   measured {std:.1f} %")

# ---------------------------------------------------------------- Sec. 4.3
head("Sec. 4.3  sampling-time repair in 2-D (results/fix.json)")
fix = load("fix.json")


def fx(k, mode, noise, nfe, key):
    return np.mean([r[key] for r in fix if (r["k"], r["mode"], r["noise"], r["nfe"]) == (k, mode, noise, nfe)])


for k in (2, 8):
    for mode, noise in (("independent", "normal"), ("classwise", "normal"), ("ot", "normal"), ("ot", "coupled"), ("ot", "gauss")):
        print(f"  K={k} {mode:11s} noise {noise:7s}: wrong-class mass {fx(k, mode, noise, 100, 'leak'):.3f}   KL at 1 / 4 / 100 steps "
              + " / ".join(f"{fx(k, mode, noise, n, 'kl'):.2f}" for n in (1, 4, 100)))

head("Sec. 4.3  sampling-time repair on MNIST (results/mnist_fix.json)")
mf = load("mnist_fix.json")["rows"]
for mode, noise in (("independent", "normal"), ("classwise", "normal"), ("ot", "normal"), ("ot", "coupled"), ("ot", "gauss")):
    def v(nfe, key):
        return [r[key] for r in mf if (r["mode"], r["noise"], r["nfe"]) == (mode, noise, nfe)]
    print(f"  {mode:11s} noise {noise:7s}: accuracy at 50 steps {ms(v(50, 'label_acc'), 100, 1)} %   feature distance at 4 steps "
          f"{ms(v(4, 'feature_distance'), 1, 1)}, at 50 steps {np.mean(v(50, 'feature_distance')):.1f}")
print("  (norm of the per-class noise mean, 1.2, and the score of 2000 real images, 11.8, are printed by mnist_fix.py)")

# ---------------------------------------------------------------- Sec. 5
head("Sec. 5  KL of class-wise OT in 2-D (results/causes.json, parts 'kl' and 'width')")
for mode, block, nfe in sorted({(r["mode"], r["block"], r["nfe"]) for r in causes["kl"]}):
    v = [r for r in causes["kl"] if (r["mode"], r["block"], r["nfe"]) == (mode, block, nfe)]
    print(f"  {mode:13s} {block:3d} per OT problem, {nfe:4d} steps: KL {np.mean([r['kl'] for r in v]):.3f}  "
          f"of which stray samples {np.mean([r['kl_stray'] for r in v]):.3f}")
kl = {}
for mode, width in sorted({(r["mode"], r["width"]) for r in causes["width"]}):
    v = [r for r in causes["width"] if (r["mode"], r["width"]) == (mode, width)]
    kl[(mode, width)] = np.mean([r["kl"] for r in v])
    print(f"  {mode:11s} width {width:4d}: KL {kl[(mode, width)]:.3f}  tangential std {np.mean([r['tangential_std'] for r in v]):.3f} (true 0.30)")
for width in (256, 1024):
    print(f"  KL gap class-wise OT - independent at width {width}: {kl[('classwise', width)] - kl[('independent', width)]:.3f}")
