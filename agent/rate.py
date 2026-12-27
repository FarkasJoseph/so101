"""How good is a skill, or a whole order? This runs it at random simulated desks, four at once, and says how often it came out right, how long it takes, and what went wrong most often, with a picture of each.
All that by where the simulator has everything, never by what the arm says. The same desks each time, so two versions can be compared.

    uv run agent/rate.py 'stand_up("domino")' --things "domino,eraser,clear plastic cup"
    uv run agent/rate.py 'pour_cup()' 'topple_row(name="domino", knock=True)' 'pack_cup("domino", "eraser")' --desks 8
    uv run agent/rate.py 'stack_flat()' --things "domino:3" --right 'max(a["at"][2] for a in after.values()) > 18'

Several programs run one after another at the same desk, as an order does. Give --right once for each of them that isn't in GOALS.
"""
import argparse
import ast
import collections
import contextlib
import ctypes
import os
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DESK = "clear plastic cup,domino:5,eraser"
SIZES = {"clear plastic cup": (91, 91, 77), "domino": (50, 25, 8), "eraser": (61, 20, 14)}
GOALS = {  # what a skill is there for: a name that its call begins with, in words, and by the record T of what happened from a to b (s)
    "pour": ("the cup stands and nothing is left in it", lambda T, a, b: T.upright(b) and not T.inside(b)),
    "topple_row.*knock": ("all stood at once, and none stands now", lambda T, a, b: T.most(a, b)[0] >= T.dominoes and not T.stand(b)),
    "topple_row": ("all stand in the row", lambda T, a, b: len(T.stand(b)) >= T.dominoes),
    "pack": ("the cup stands and all is in it", lambda T, a, b: len(T.inside(b)) == len(T.loose)),
    "stand_up": ("one more stands", lambda T, a, b: len(T.stand(b)) > len(T.stand(a)))}


def laid(kinds, full):
    """rng to the things on one desk: the dominoes in the cup, or that empty on the arm's right. Where all the rest goes is up to scatter()."""
    from table import Thing

    def things(rng):
        out = [Thing(f"{name} {k + 1}" if n > 1 else name, "pink" if name == "eraser" else "white", size, shape="cup" if "cup" in name else "box") for name, size, n in kinds for k in range(n)]
        for cup in [t for t in out if t.shape == "cup"]:
            cup.x, cup.y = (rng.uniform(165, 215), rng.uniform(-20, 60)) if full else (rng.uniform(95, 135), rng.uniform(-190, -160))
            for k, t in enumerate(t for t in out if full and "domino" in t.name):
                t.x, t.y, t.z, t.turn = cup.x + rng.normal(0, 2), cup.y + rng.normal(0, 2), 5 + 13 * k, rng.uniform(0, 180)
        return out
    return things


def run(job):
    """One desk. Returns for each program whether it came out right, what the arm took it for, and its seconds; and [(desk, what went wrong, a picture)]."""
    programs, rights, kinds, full, seed, folder = job
    from pretend import lie, robot_at
    from truth import WAIT, Truth
    steps, wrong = [], []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as log, robot_at(laid(kinds, full), seed, log, left=110) as robot:
        kin, clock = robot.hands.kin, robot.bus.clock
        kin.lo[0], kin.hi[0], kin.lo[4], kin.hi[4] = -110, 65, -135, 50  # as the real one may turn since 26 December
        clock.sleep(1.5)
        T = Truth(robot)
        T.dominoes = sum(n.startswith("domino") for n in T.loose)
        for program, right in zip(programs, rights):
            a, before, call = clock.t, lie(robot.bus), is_call(program)
            robot.run_fresh("came = " * call + program, True)
            b, came = clock.t, call and robot.world.get("came")
            clock.sleep(WAIT + .5)
            well = GOALS[right][1](T, a, b + WAIT) if right in GOALS else eval(right, dict(before=before, after=lie(robot.bus), np=np)) if right else True
            gave_up = [re.sub(r"^Line \d+[^:]*: ", "", line).split(". The ")[0] for line in robot.said if "The program ended there" in line or "The next program first" in line]
            says = not gave_up and (not call or str(came) not in ("False", "0"))
            steps.append((bool(well), says, b - a))
            went = T.went(a, b, chain=right == "topple_row.*knock")
            if gave_up:
                went.append((b, "it gave up: " + re.sub(r"-?\d+(\.\d+)?", "#", re.sub(r"^\w+Error\(['\"]|['\"]\)$", "", gave_up[-1]))[:110]))
            elif says and not well:
                went.append((b, "it took it for done, and it wasn't"))
            for when, what in went:
                if what not in [w for _, w, _ in wrong]:
                    wrong.append((seed, what, Path(folder) / f"desk{seed}_{len(wrong)}.jpg"))
                    T.still(when, wrong[-1][2])
    return steps, wrong


def is_call(program):
    """One call and nothing else: then what it returns counts."""
    with contextlib.suppress(SyntaxError):
        return isinstance(ast.parse(program.strip(), mode="eval").body, ast.Call)
    return False


def goal(program):
    return next((name for name in GOALS if re.match(name, program.strip())), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("programs", nargs="+", help="a call, or any program as the arm would get it")
    ap.add_argument("--desks", type=int, default=8)
    ap.add_argument("--at-once", type=int, default=4, help="how many simulators. Each takes 1 GB")
    ap.add_argument("--first", type=int, default=1, help="the number of the first desk")
    ap.add_argument("--things", default=DESK, help='what lies there: "case:3,sticky note"')
    ap.add_argument("--full", action="store_true", help="the dominoes are in the cup at first. They are anyway if the first program pours")
    ap.add_argument("--right", action="append", default=[], help="Python that says whether the desk is right after a program, from before and after: {name: dict(at=[x, y, z], turn=, rises=, size=, shape=)}, as for practice.py")
    args = ap.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal, and so are the simulators
    more = iter(args.right)
    rights = [goal(p) or next(more, None) for p in args.programs]
    kinds = [(name.strip(), SIZES.get(name.strip(), (60, 22, 14)), int(n or 1)) for name, _, n in (part.partition(":") for part in args.things.split(","))]
    began, folder = time.time(), tempfile.mkdtemp(prefix="rate_")
    with ProcessPoolExecutor(min(args.at_once, args.desks)) as pool:
        came = [*pool.map(run, [(args.programs, rights, kinds, args.full or args.programs[0].startswith("pour"), args.first + k, folder) for k in range(args.desks)])]
    print(f"{args.desks} desks in {time.time() - began:.0f} s")
    for k, program in enumerate(args.programs):
        well, says, took = zip(*[steps[k] for steps, _ in came])
        print(f"{sum(well):3} of {len(well)} right, it said so {sum(says)} times, {np.mean(took):4.0f} s of the arm's time   {program.strip()[:70]}   ({GOALS[rights[k]][0] if rights[k] in GOALS else rights[k] or 'no goal given'})")
    print("What went wrong, and at how many desks:")
    rows = [row for _, wrong in came for row in wrong]
    for what, n in collections.Counter(what for _, what, _ in rows).most_common(12):
        print(f"{n:3} of {args.desks}  {what}   {next(file for _, w, file in rows if w == what)}")


if __name__ == "__main__":
    main()
