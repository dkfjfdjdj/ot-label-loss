"""Figures and tables of the report, built from the result files in results/ and written to figures/.

Usage (from the repository root):
  python figures/make_figures.py fig1      # Figure 1: wrong-class mass vs OT batch size, label noise, number of classes
  python figures/make_figures.py fig2      # Figure 2: quality vs Euler steps for the sampling-time repair
  python figures/make_figures.py tables    # Table 1 (reproduction) and Table 2 (noise intervention) as .tex
  python figures/make_figures.py           # everything
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE.parent / "results"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, SECOND, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 7, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SECOND,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 7.5, "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.fontsize": 6.8,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def load(name):
    return json.loads((OUT / name).read_text())


def ms(values):
    return float(np.mean(values)), float(np.std(values))


def fig1():
    runs = list(load("explore.json").values())

    def leak(k, rho, mode, block):
        return ms([r["nfe100"]["leak"] for r in runs if (r["k"], r["rho"], r["mode"], r["block"]) == (k, rho, mode, block)])

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.7))
    kw = dict(lw=1.5, ms=4, capsize=1.5, elinewidth=0.8)

    ax = axes[0]                                     # OT block size (block 1 = independent coupling)
    blocks = [1, 4, 16, 64, 256]
    m = [leak(2, 0.1, "independent", 256)] + [leak(2, 0.1, "ot", b) for b in blocks[1:]]
    ax.errorbar(blocks, [v[0] for v in m], [v[1] for v in m], color=ORANGE, marker="o", **kw, label="class-blind OT")
    m = [leak(2, 0.1, "classwise", b) for b in (16, 64, 256)]
    ax.errorbar([16, 64, 256], [v[0] for v in m], [v[1] for v in m], color=AQUA, marker="s", **kw, label="class-wise OT")
    ax.axhline(0.1, color=MUTED, lw=0.7, ls=":")
    ax.text(1, 0.035, "truth = label noise 0.1", color=MUTED, fontsize=6)
    ax.set_xscale("log", base=2); ax.set_xticks(blocks); ax.set_xticklabels(["1", "4", "16", "64", "256"]); ax.minorticks_off()
    ax.set_xlabel("samples per OT problem"); ax.set_ylabel("mass generated in a wrong class")
    ax.set_title("(a) K = 2, label noise 0.1"); ax.set_ylim(0, 0.55)

    ax = axes[1]                                     # label noise
    rhos = [0.05, 0.1, 0.25, 0.4, 0.5]
    m = [leak(2, r, "ot", 256) for r in [0.0] + rhos]
    ax.errorbar([0.0] + rhos, [v[0] for v in m], [v[1] for v in m], color=ORANGE, marker="o", **kw)
    m = [leak(2, r, "classwise", 256) for r in [0.0] + rhos]
    ax.errorbar([0.0] + rhos, [v[0] for v in m], [v[1] for v in m], color=AQUA, marker="s", **kw)
    ax.plot([0, 0.5], [0, 0.5], color=MUTED, lw=0.7, ls=":")
    ax.text(0.3, 0.22, "truth", color=MUTED, fontsize=6, rotation=38)
    ax.set_xlabel("label noise"); ax.set_title("(b) K = 2, 256 per problem"); ax.set_ylim(0, 0.55)

    ax = axes[2]                                     # number of classes
    ks = [2, 4, 8]
    m = [leak(k, 0.1, "ot", 256) for k in ks]
    ax.errorbar(ks, [v[0] for v in m], [v[1] for v in m], color=ORANGE, marker="o", **kw)
    m = [leak(k, 0.1, "classwise", 256) for k in ks]
    ax.errorbar(ks, [v[0] for v in m], [v[1] for v in m], color=AQUA, marker="s", **kw)
    ax.plot(ks, [1 - 1 / k for k in ks], color=MUTED, lw=0.9, ls="-.", marker="^", ms=3, label="label ignored, 1 − 1/K")
    ax.axhline(0.1, color=MUTED, lw=0.7, ls=":")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels(["2", "4", "8"]); ax.minorticks_off()
    ax.set_xlabel("number of classes K"); ax.set_title("(c) label noise 0.1"); ax.set_ylim(0, 0.95)

    for ax in axes:
        ax.grid(True, axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    h = axes[0].get_legend_handles_labels()
    h2 = axes[2].get_legend_handles_labels()
    fig.legend(h[0] + h2[0], h[1] + h2[1], loc="upper center", ncol=3, frameon=False, columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    fig.savefig(HERE / "fig1.pdf")
    print("wrote fig1.pdf")


SERIES = [("independent", "normal", "independent coupling", BLUE, "o", "-"),
          ("classwise", "normal", "class-wise OT", AQUA, "s", "-"),
          ("ot", "normal", "class-blind OT", ORANGE, "o", "-"),
          ("ot", "coupled", "class-blind OT + coupled noise", YELLOW, "D", "-"),
          ("ot", "gauss", "class-blind OT + Gaussian noise", MAGENTA, "v", "-")]


def fig2():
    two_d, mnist = load("fix.json"), load("mnist_fix.json")["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.7))
    panels = [(axes[0], [r for r in two_d if r["k"] == 2], "kl", [1, 4, 100], "(a) 2-D, K = 2", "KL to the exact target"),
              (axes[1], [r for r in two_d if r["k"] == 8], "kl", [1, 4, 100], "(b) 2-D, K = 8", "KL to the exact target"),
              (axes[2], mnist, "feature_distance", [1, 4, 50], "(c) MNIST", "feature distance")]
    for ax, rows, key, nfes, title, ylabel in panels:
        for mode, noise, label, color, marker, ls in SERIES:
            v = [ms([r[key] for r in rows if (r["mode"], r["noise"], r["nfe"]) == (mode, noise, n)]) for n in nfes]
            ax.errorbar(range(len(nfes)), [a for a, _ in v], [b for _, b in v], color=color, marker=marker, ls=ls,
                        lw=1.5, ms=4, capsize=1.5, elinewidth=0.8, label=label, markeredgecolor="#fcfcfb", markeredgewidth=0.5)
        ax.set_yscale("log"); ax.set_xticks(range(len(nfes))); ax.set_xticklabels([str(n) for n in nfes])
        ax.set_xlabel("Euler steps"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True, axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="y", which="minor", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.83), w_pad=0.8)
    fig.savefig(HERE / "fig2.pdf")
    print("wrote fig2.pdf")


def tables():
    d = load("c2ot_repro.json")
    rows = [r for r in d["rows"] if r["iters"] == 20000 and r.get("shuffle", True)]
    paper = {"fm": ("2.573 $\\pm$ 0.112", "0.059 $\\pm$ 0.029", "91.1"), "ot": ("0.483 $\\pm$ 0.059", "0.462 $\\pm$ 0.025", "32.9"),
             "c2ot": ("0.048 $\\pm$ 0.010", "0.018 $\\pm$ 0.006", "58.9")}
    names = {"fm": "Independent", "ot": "Class-blind OT", "c2ot": "Class-wise OT"}
    lines, seeds = [], set()
    for m in ("fm", "ot", "c2ot"):
        rs = [r for r in rows if r["method"] == m]
        seeds.add(len(rs))
        f = lambda k, p=3: "%.*f $\\pm$ %.*f" % ((p,) + ms([r[k] for r in rs])[:1] + (p,) + ms([r[k] for r in rs])[1:])
        lines.append(f"{names[m]} & {paper[m][0]} & {f('euler1')} & {paper[m][1]} & {f('adaptive')} & {paper[m][2]} & "
                     f"{ms([r['nfe'] for r in rs])[0]:.1f} & {100 * ms([r['wrong_adaptive'] for r in rs])[0]:.1f} \\\\")
    (HERE / "tab_repro.tex").write_text("\n".join(lines) + "\\bottomrule\n")
    (HERE / "tab_repro_seeds.tex").write_text("\\newcommand{\\reproseeds}{%s}\n" % ("--".join(str(x) for x in sorted(seeds)) if len(seeds) > 1 else min(seeds)))

    c = defaultdict(list)                                        # 2-D interventions, 100 Euler steps
    for r in load("causes.json")["prior"]:
        c[(r["k"], r["mode"], r["block"])].append(r)
    p = defaultdict(list)                                        # MNIST interventions, 50 Euler steps
    for r in load("mnist_prior.json")["rows"]:
        p[(r["mode"], r["pool"])].append(r)
    f2 = lambda rs, name: "%.3f" % ms([r[name]["leak"] for r in rs])[0]
    fm = lambda rs, name: "%.1f $\\pm$ %.1f" % tuple(100 * v for v in ms([r[name] for r in rs]))
    lines = [
        f"2-D $K{{=}}2$, class-blind OT: wrong-class mass & {f2(c[(2, 'ot', 256)], 'normal')} & {f2(c[(2, 'ot', 256)], 'skewed')} & {f2(c[(2, 'ot', 256)], 'swapped')} \\\\",
        f"2-D $K{{=}}8$, class-blind OT: wrong-class mass & {f2(c[(8, 'ot', 256)], 'normal')} & {f2(c[(8, 'ot', 256)], 'skewed')} & {f2(c[(8, 'ot', 256)], 'swapped')} \\\\",
        f"MNIST, class-blind OT: label accuracy (\\%) & {fm(p[('ot', 512)], 'normal')} & {fm(p[('ot', 512)], 'skewed')} & {fm(p[('ot', 512)], 'swapped_label')} \\\\",
        f"MNIST, independent: label accuracy (\\%) & {fm(p[('independent', 128)], 'normal')} & {fm(p[('independent', 128)], 'skewed')} & {fm(p[('independent', 128)], 'swapped_label')} \\\\",
    ]
    (HERE / "tab_prior.tex").write_text("\n".join(lines) + "\\bottomrule\n")
    print("wrote tab_repro.tex, tab_prior.tex")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig1", "fig2", "tables"]:
        {"fig1": fig1, "fig2": fig2, "tables": tables}[name]()
