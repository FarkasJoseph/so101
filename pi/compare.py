"""What is each part of pi1 worth? Trains every version from a few seeds, lets each drive the same tables, and draws the
result: `uv run compare.py --steps 5000 --seeds 3`. It carries on where it stopped.

Seeds matter: two runs of the same version can differ by more than two versions do. So every seed gets its own dot, and it
prints how often luck alone would put a version this far from the full one.
"""
import argparse
import json
import subprocess
import sys

import numpy as np
from scipy.stats import dunnett

import evaluate as E
from train import RUNS

VERSIONS = {"full": "everything, together", "bolted": "the robot's data last", "novideo": "never draws the future",
            "noreason": "never learns to say its step", "robot": "the robot's data only"}
TITLES = dict(zip(E.KINDS, ("one it practised", "a new pair of colours", "a new cube colour", "a list of two", "a list of three")))


def run(steps, seeds):
    for seed in seeds:
        for v in VERSIONS:
            out = RUNS / f"{v}-{seed}"
            if not (out / "model.pt").exists():  # each in its own process, so the GPU's memory is given back
                subprocess.run([sys.executable, "train.py", v, "--steps", str(steps), "--seed", str(seed)], check=True)
            if not (out / "score.json").exists():
                subprocess.run([sys.executable, "evaluate.py", str(out / "model.pt")], check=True)


def scores(seeds, what="success"):
    """{version: (seeds, kinds)}, from the runs that are done."""
    out = {}
    for v in VERSIONS:
        files = [RUNS / f"{v}-{s}" / "score.json" for s in seeds]
        got = [json.loads(f.read_text())["tables"] for f in files if f.exists()]
        out[v] = np.array([[g[k][what] for k in E.KINDS] for g in got]).reshape(-1, len(E.KINDS))
    return out


def draw(table, file):
    """A panel for each kind of table, a row for each version: a dot for each seed, a bar for their mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": "#191919", "axes.edgecolor": "#d9d9d9"})
    fig, axes = plt.subplots(1, len(E.KINDS), figsize=(11, 2.9), sharey=True, layout="constrained")
    for i, (ax, kind) in enumerate(zip(axes, E.KINDS)):
        for y, (v, t) in enumerate(table.items()):
            color = "#257de0" if v == "full" else "#9c9c9c"
            ax.barh(y, 100 * t[:, i].mean(), .5, color=color, alpha=.35)
            ax.plot(100 * t[:, i], [y] * len(t), "o", color=color, ms=6, mec="white", mew=1, clip_on=False)
        ax.set(xlim=(0, 104), xticks=[0, 50, 100], xticklabels=["0", "50", "100%"], yticks=range(len(table)), yticklabels=VERSIONS.values())
        ax.set_title(TITLES[kind], loc="left", fontsize=10)
        ax.grid(axis="x", color="#ececec", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors="#666666")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel("lists finished, of 400 tables of each kind. A dot is one training run, a bar their mean", x=.995, ha="right",
                  fontsize=9, color="#666666")
    fig.savefig(file, dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    run(args.steps, range(args.seeds))
    for what in ("success", "steps done"):
        table = scores(range(args.seeds), what)
        print(what)
        for v, t in table.items():
            print(f"  {v:9s}", "  ".join(f"{k} {100 * m:3.0f} ({100 * a:.0f} to {100 * b:.0f})" for k, m, a, b in zip(E.KINDS, t.mean(0), t.min(0), t.max(0))))
        if args.seeds > 1:
            means = [t.mean(1) for t in table.values()]  # over the five kinds of table, for each seed
            for v, m, p in zip(list(VERSIONS)[1:], means[1:], dunnett(*means[1:], control=means[0]).pvalue):
                print(f"  {v:9s} {100 * (m.mean() - means[0].mean()):+.0f} points against full; luck does that {p:.0%} of the time")
    draw(scores(range(args.seeds)), RUNS.parent / "compare.png")
