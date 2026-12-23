"""What would break a trained mini pi1 on a real arm? Makes one thing at a time as wrong as real life makes it, and counts:

    uv run stress.py runs/final/model.pt        # about 20 minutes. Writes stress.json beside the model
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import evaluate as E
import render
import world as W

WOOD, WHITE, DARK = (.55, .38, .24), (.97, .97, .97), (.16, .16, .18)
CASES = {
    "as in training": {},
    "joints that stick 3 times as hard": dict(friction=3),
    "joint zeros 1 degree off": dict(zeros=1),
    "joint zeros 2 degrees off": dict(zeros=2),
    "fixed camera 1 cm and 1 degree off": dict(front=1),
    "fixed camera 3 cm and 3 degrees off": dict(front=3),
    "wrist camera 3 mm and 3 degrees off": dict(wrist=1),
    "pictures 0.2 s late": dict(late=2),
    "a dimmer room": dict(light=(.6, .6, .6)),
    "warm light": dict(light=(1.1, .95, .7)),
    "a white table": dict(table=WHITE),
    "a brown table": dict(table=WOOD),
    "a dark table": dict(table=DARK),
    "a table with a pattern": dict(pattern=True),
    "all of it, mildly": dict(friction=3, zeros=1, front=1, wrist=1, late=1, light=(.85, .8, .7), table=WOOD),
}


@torch.no_grad()
def run(policy, kind, n, friction=1, zeros=0, front=0, wrist=0, late=0, light=(1, 1, 1), table=None, pattern=False):
    """Share of n tables finished. zeros and the cameras' errors are typical ones, dealt anew for each table. late: actions
    the arm carries on with before a new plan arrives."""
    usual, W.FRICTION = W.FRICTION, W.FRICTION * friction
    tables, rng = E.Tables([kind], n), np.random.default_rng(3)
    W.FRICTION = usual
    see = render.Renderer(n, varied=pattern, tops=99)  # patterns that training never drew
    gpu = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32).cuda()
    if pattern:
        see.matid[:, see.table] = torch.tensor(rng.choice(see.tops, n), dtype=torch.int32).cuda()
    if table:
        see.rgba[:, 0, :3] = gpu(table)
    see.cam_pos[:, 1 - see.cam] += gpu(.003 * wrist * rng.normal(size=(n, 3)))
    see.cam_quat[:, 1 - see.cam] = torch.nn.functional.normalize(see.cam_quat[:, 1 - see.cam] + gpu(np.radians(3) / 2 * wrist * rng.normal(size=(n, 4))), dim=1)
    off, camera, light = gpu(np.radians(zeros) * rng.normal(size=(n, 6)) * [1, 1, 1, 1, 1, 0]), see.nudge(rng, front), gpu(light)
    plan = None
    while any(tables.running(i) for i in range(n)):
        q = tables.qpos()
        pictures = [(p * light).clamp(0, 255).byte() for p in see(q, tables.spots, tables.cubes, tables.pads, camera=camera)]
        new = (policy(*pictures, q[:, :6] - off, tables.ask)[0] + off[:, None]).cpu().numpy()
        if late:  # the old plan goes on while the new one is on its way, and that is joined where it has got to
            tables.move(plan[:, 8:8 + late] if plan is not None else q[:, None, :6].cpu().numpy())
        tables.move(new[:, late:8])
        plan = new
    return E.score(tables)[kind]["success"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("-n", type=int, default=200, help="tables of each kind")
    a = ap.parse_args()
    policy, out = E.Policy(a.file), {}
    print(f"{'finished':>50s}  one placement  a list of three")
    for name, wrong in CASES.items():
        torch.manual_seed(0)
        out[name] = [run(policy, kind, a.n, **wrong) for kind in ("seen", "three")]
        print(f"{name:>50s}  {out[name][0]:13.0%}  {out[name][1]:15.0%}", flush=True)
        (Path(a.file).parent / "stress.json").write_text(json.dumps(out, indent=1))
