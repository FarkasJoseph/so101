"""Practice: a trained mini pi1 drives, and from every place it gets itself into, the expert shows how it would carry on
(DAgger). Copying an expert only shows where the expert goes; this shows the way back from the model's own mistakes.

    uv run practice.py runs/final/model.pt --rounds 4 --steps 2000     # writes runs/final-practised/model.pt
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

import data as D
import evaluate as E
import render
import train as T
import world as W

SHOW = 32  # actions the expert shows from each place: enough for a chunk from any of the first half


def lists(rng, _):
    """A to-do list like those the robot learned from: (cube colours, pad colours, list)."""
    k = rng.choice([1, 2, 3], p=[.4, .3, .3])
    todo = np.stack([rng.permutation(W.NCUBE)[:k], rng.permutation(W.NPAD)[:k]], 1)
    return *D.paint(rng, todo, True), todo


def show(moments):
    """What the expert does from each moment (joints and objects, their speeds, the arm's goals, the pads, the list):
    joints and objects, actions and which placement, a row for each action."""
    e, out = W.Env(W.make_model()), []
    for qpos, qvel, goal, pads, todo in moments:
        mujoco.mj_resetData(e.m, e.d)
        e.d.qpos[:], e.d.qvel[:], e.d.ctrl[:], e.goal = qpos, qvel, goal, goal.copy()
        e.d.mocap_pos[:, :2], e.d.mocap_pos[:, 2] = pads, .0005
        mujoco.mj_forward(e.m, e.d)
        expert, rows = W.Expert(e, todo), []
        for _ in range(SHOW):
            job = expert.current()
            q = e.state()[0]
            rows.append((q, expert.act(), len(todo) if job is None else [tuple(t) for t in todo].index(tuple(job))))
            e.step(rows[-1][1])
        out.append([np.array(x) for x in zip(*rows)])
    return out


def collect(policy, n, seed):
    """n tables driven by the policy, and the expert's lessons from every moment it looked. In data.py's format."""
    tables, seen = E.Tables(["practice"], n, seed, lists), []

    def watch(tables, *_):
        for i, e in enumerate(tables.env):
            if tables.running(i):
                seen.append((*(x.copy() for x in (e.d.qpos, e.d.qvel, e.goal, e.d.mocap_pos[:, :2])), tables.colors[i][2]))

    E.drive(policy, tables, render.Renderer(n), watch=watch)
    won = np.mean([all(tables.placed(i)) for i in range(n)])
    with ProcessPoolExecutor(8) as pool:
        out = [x for part in pool.map(show, [seen[i::64] for i in range(64)]) for x in part]
    seen = [x for i in range(64) for x in seen[i::64]]  # in the same order
    ends = SHOW * np.arange(1, len(out) + 1)
    cut = np.zeros(ends[-1], bool)
    cut[ends - 1] = True  # nothing is known after a lesson's last action: chunks that run past it don't count there
    return won, {"q": np.concatenate([x[0] for x in out]).astype(np.float32), "a": np.concatenate([x[1] for x in out]).astype(np.float32),
                 "stage": np.concatenate([x[2] for x in out]).astype(np.int8), "pushed": cut, "tip": np.zeros((ends[-1], 5), np.float32),
                 "start": ends - SHOW, "end": ends, "pads": np.array([x[3] for x in seen], np.float32),
                 "todo": np.array([np.pad(x[4], ((0, 3 - len(x[4])), (0, 0)), constant_values=-1) for x in seen])}


def practise(file, rounds, tables, steps, pace, robot):
    name, lessons = Path(file).parent.name + "-practised", []
    for r in range(rounds):
        won, new = collect(E.Policy(file), tables, 1000 + r)
        lessons.append(new)
        print(f"round {r + 1}: it finished {won:.0%} of {tables} practice lists; {len(new['end'])} lessons", flush=True)
        file = T.train("full", steps, seed=100 + r, pace=pace, robot=robot, name=name, start=file, lessons=lessons) / "model.pt"
    return file


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tables", type=int, default=400, help="lists it tries each round")
    ap.add_argument("--steps", type=int, default=1500, help="training after each round")
    ap.add_argument("--pace", type=float, default=.4, help="of learning, against training from nothing")
    ap.add_argument("--robot", type=int, default=0, help="how many recorded episodes to keep learning from (0: all)")
    practise(**vars(ap.parse_args()))
