"""What is each part of pi1 worth? Trains every version from a few seeds, lets each drive the same tables, and draws the
result: `uv run compare.py --steps 5000 --seeds 3`. It carries on where it stopped.

Seeds matter: two runs of the same version can differ by more than two versions do, so every seed gets its own dot.
"""
import argparse
import json
import subprocess
import sys

import numpy as np

import evaluate as E
from train import RUNS

VERSIONS = {"full": "everything, together", "bolted": "actions bolted on later", "novideo": "never draws the future",
            "noreason": "never says its step", "robot": "robot data only"}
EXPERT = [2.8, 6.3, 9.4]  # s it takes for a list of one, two, three


def run(steps, seeds):
    for seed in seeds:
        for v in VERSIONS:
            out = RUNS / f"{v}-{seed}"
            if not (out / "score.json").exists():  # each in its own process, so the GPU's memory is given back
                subprocess.run([sys.executable, "train.py", v, "--steps", str(steps), "--seed", str(seed)], check=True)
                subprocess.run([sys.executable, "evaluate.py", str(out / "model.pt")], check=True)


def scores(seeds, what="success"):
    """{version: (seeds, kinds)}, from the runs that are done."""
    out = {}
    for v in VERSIONS:
        files = [RUNS / f"{v}-{s}" / "score.json" for s in seeds]
        got = [json.loads(f.read_text())["tables"] for f in files if f.exists()]
        out[v] = np.array([[g[k][what] for k in E.KINDS] for g in got]).reshape(-1, len(E.KINDS))
    return out


def horizon(progress):
    """PI's task horizon in miniature: how long a list it still gets half done, in the seconds the expert needs for it.
    progress: the share of steps done on lists of one, two and three."""
    if progress[-1] >= .5:
        return f"past {EXPERT[-1]} s"
    if progress[0] < .5:
        return f"under {EXPERT[0]} s"
    return f"{np.interp(-.5, -np.minimum.accumulate(progress), EXPERT):.1f} s"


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
            ax.plot(100 * t[:, i], [y] * len(t), "o", color=color, ms=6, mec="white", mew=1)
        ax.set(xlim=(0, 104), xticks=[0, 50, 100], xticklabels=["0", "50", "100%"], yticks=range(len(table)), yticklabels=VERSIONS.values())
        ax.set_title(kind, loc="left", fontsize=10)
        ax.grid(axis="x", color="#ececec", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors="#666666")
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.savefig(file, dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    run(args.steps, range(args.seeds))
    table = scores(range(args.seeds))
    for v, t in table.items():
        print(f"{v:9s}", "  ".join(f"{k} {100 * m:3.0f} ({100 * a:.0f} to {100 * b:.0f})" for k, m, a, b in zip(E.KINDS, t.mean(0), t.min(0), t.max(0))))
    for v, t in scores(range(args.seeds), "steps done").items():
        print(f"{v:9s} gets half of a list done up to: {horizon(t.mean(0)[[0, 3, 4]])}")
    draw(table, RUNS.parent / "compare.png")
