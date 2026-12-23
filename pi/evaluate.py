"""Lets a trained mini pi1 drive the simulated arm, and scores it: `uv run evaluate.py runs/full-0/model.pt`.

Every model gets the same tables, and the same noise to start its actions from:

    seen      one placement, colours and pairs the robot practised
    new pair  both colours known, but the robot was never shown this cube going on this pad
    new cube  a purple or orange cube, which only the hand videos and the questions had. The other one is there too
    two       a list of two placements
    three     a list of three
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import data as D
import model as M
import render
import world as W

KINDS = ["seen", "new pair", "new cube", "two", "three"]
LIMIT = 60  # actions per placement before it counts as failed: twice what the expert takes
STILL = 8  # and how many a finished table has to stay finished: letting go badly can drag a cube off again


class Policy:
    """The model in a checkpoint, as something that turns pictures and joint angles into joint goals."""

    def __init__(self, file):
        c = torch.load(file, weights_only=False)
        self.net, self.stats, self.reason = M.MiniPi(c["config"]).cuda().eval(), c["stats"], c["reason"]
        self.net.load_state_dict(c["model"])

    def __call__(self, front, wrist, state, ask):
        with torch.autocast("cuda", torch.bfloat16):
            step = self.net.say(front, ask, wrist, state) if self.reason else None
            return D.decode(self.net.act(front, wrist, state, ask, step), state, self.stats), step


def table(rng, kind):
    """Colours and a to-do list of one kind: (cubes, pads, todo)."""
    k = {"two": 2, "three": 3}.get(kind, 1)
    while True:
        todo = np.stack([rng.permutation(W.NCUBE)[:k], rng.permutation(W.NPAD)[:k]], 1)
        cubes, pads = rng.permutation(D.KNOWN)[:3], rng.permutation(D.KNOWN)[:3]
        if kind == "new cube":  # both of them, so that it has to know which is which
            i = todo[0, 0]
            cubes[[i, (i + 1) % W.NCUBE]] = rng.permutation([D.KNOWN, D.KNOWN + 1])
        new = [(cubes[i], pads[j]) in D.HELD_PAIRS for i, j in todo]
        if any(new) == (kind == "new pair"):
            return cubes, pads, todo


class Tables:
    """Many simulated tables, each with an arm and a to-do list, moved in step with each other."""

    def __init__(self, kinds, n, seed=12345, make=table):
        model = W.make_model()
        rng = np.random.default_rng(seed)
        self.kind = [k for k in kinds for _ in range(n)]
        self.colors = [make(rng, k) for k in self.kind]
        self.env = [W.Env(model).reset(rng, c, p) for c, p, _ in self.colors]
        self.cubes, self.pads = (torch.tensor(np.array([c[i] for c in self.colors])).cuda() for i in (0, 1))
        self.spots = torch.tensor(np.array([e.d.mocap_pos[:, :2] for e in self.env]), dtype=torch.float32).cuda()
        self.ask = torch.tensor([D.say(D.instruction(t, c, p), D.ASK) for c, p, t in self.colors]).cuda()
        self.limit = [LIMIT * len(t) for _, _, t in self.colors]
        self.took, self.still = [0] * len(self.env), [0] * len(self.env)  # actions so far, and since everything was in place
        self.right, self.lifted = np.zeros(len(self.env), bool), np.zeros(len(self.env), bool)
        self.pool = ThreadPoolExecutor(min(12, os.cpu_count() // 2))

    def __len__(self):
        return len(self.env)

    def qpos(self):
        return torch.tensor(np.array([e.d.qpos for e in self.env]), dtype=torch.float32).cuda()

    def placed(self, i):
        return [self.env[i].placed(*t) for t in self.colors[i][2]]

    def running(self, i):
        return self.took[i] < self.limit[i] and self.still[i] < STILL

    def move(self, actions):
        """actions (tables, k, 6), numpy. A table that is finished or out of time stays as it is."""
        def one(i):
            e, first = self.env[i], self.colors[i][2][0][0]
            for a in actions[i]:
                if not self.running(i):
                    return
                e.step(a)
                self.took[i] += 1
                self.still[i] = self.still[i] + 1 if all(self.placed(i)) else 0
                up = [c for c in range(W.NCUBE) if e.cube(c)[2] > .03 and e.held(c)]
                self.lifted[i] |= bool(up)
                self.right[i] |= first in up
        list(self.pool.map(one, range(len(self.env))))


def drive(policy, tables, see, execute=8, watch=None):
    """Runs every table to its end: look, decide, do the first `execute` actions, look again."""
    while any(tables.running(i) for i in range(len(tables))):
        q = tables.qpos()
        front, wrist = see(q, tables.spots, tables.cubes, tables.pads)
        actions, step = policy(front, wrist, q[:, :6], tables.ask)
        if watch:
            watch(tables, front, wrist, actions, step)
        tables.move(actions[:, :execute].cpu().numpy())


def score(tables):
    out = {}
    for kind in dict.fromkeys(tables.kind):
        at = [i for i, k in enumerate(tables.kind) if k == kind]
        done = np.array([np.mean(tables.placed(i)) for i in at])
        won = done == 1
        out[kind] = {"n": len(at), "success": float(won.mean()), "steps done": float(done.mean()),
                     "lifted a cube": float(tables.lifted[at].mean()), "lifted the right one": float(tables.right[at].mean()),
                     "seconds": float(np.mean([tables.took[i] - tables.still[i] for i in at if all(tables.placed(i))] or [np.nan]) / W.HZ),
                     "won": won.tolist()}
    return out


@torch.no_grad()
def quiz(policy, n=512, batches=8):
    """Share of right answers to questions about the recorded episodes in new colours, always with the hand in the picture.
    "where" counts if it is within one square. "on" and "holding" are the questions with something to name: the answer is
    "nothing" more often than not. "list" wants the exact order, a coin toss when a cube lies on the middle of a pad."""
    data, right = D.Batches({"web": n}, seed=777, future=False), {}
    for _ in range(batches):
        b = next(data)["web"]
        with torch.autocast("cuda", torch.bfloat16):
            got = policy.net.say(b["front"], b["ask"], length=D.ANSWER)
        want, asks = b["answer"], lambda i, word: b["ask"][:, i] == D.ID[word]
        exact = ((got == want) | (want == 0)).all(1)
        near = ((got[:, :2] - want[:, :2]).abs() <= 1).all(1)
        there = want[:, 0] != D.ID["nothing"]
        for k, ok, asked in (("where", near, asks(0, "where")), ("on", exact, asks(2, "on") & there),
                             ("holding", exact, asks(2, "hand") & there), ("list", exact, asks(0, "list"))):
            right.setdefault(k, []).append(ok[asked])
    return {k: torch.cat(v).float().mean().item() for k, v in right.items()}


def evaluate(file, n, execute=8, kinds=KINDS):
    t = time.time()
    torch.manual_seed(0)
    policy, see, out = Policy(file), render.Renderer(n), {"tables": {}, "execute": execute}
    for kind in kinds:
        tables = Tables([kind], n)
        drive(policy, tables, see, execute)
        out["tables"] |= score(tables)
    out["quiz"] = quiz(policy)
    print(f"{file}, {time.time() - t:.0f} s")
    for kind, s in out["tables"].items():
        print(f"  {kind:9s} success {s['success']:.2f}  steps done {s['steps done']:.2f}  lifted a cube {s['lifted a cube']:.2f}"
              f"  the right one {s['lifted the right one']:.2f}  {s['seconds']:.1f} s")
    print("  quiz     ", {k: round(v, 2) for k, v in out["quiz"].items()}, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("-n", type=int, default=400, help="tables of each kind")
    ap.add_argument("--execute", type=int, default=8, help="actions done before looking again, of the 16 predicted")
    args = ap.parse_args()
    for f in args.files:
        s = evaluate(f, args.n, args.execute)
        with open(os.path.join(os.path.dirname(f), "score.json"), "w") as out:
            json.dump(s, out)
