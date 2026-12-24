"""Does what it says steer it? Lets a model do lists of three with its own words, with another placement swapped in for them,
and with none: `uv run words.py runs/final/model.pt`."""
import sys

import torch

import data as D
import evaluate as E
import render
import world as W

N = 60


def other(step, tables):
    """A placement at the same table that isn't the one it said."""
    out = step.clone()
    for i, (cubes, pads, _) in enumerate(tables.colors):
        said = D.words(step[i]).split()  # red cube on blue pad
        if len(said) == 5:
            c, p = (next(W.NAMES[k] for k in names if W.NAMES[k] != said[at]) for names, at in ((cubes, 0), (pads, 3)))
            out[i] = torch.tensor(D.say(f"{c} cube on {p} pad <end>", D.STEP))
    return out


for file in sys.argv[1:]:
    for how, change in (("its own words", lambda step, t: step), ("another placement", other), ("no words", lambda step, t: None)):
        torch.manual_seed(0)
        policy, tables = E.Policy(file), E.Tables(["three"], N, seed=54321)
        act = policy.net.act
        policy.net.act = lambda front, wrist, state, ask, step: act(front, wrist, state, ask, change(step, tables))
        E.drive(policy, tables, render.Renderer(N))
        print(f"{file}, {how}: {round(E.score(tables)['three']['success'] * N)} of {N} lists", flush=True)
