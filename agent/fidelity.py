"""How like the real arm is the simulated one? This has the simulated arm do again what the real one did on 26 December 2026, measures both the same way, and prints them side by side, in about a minute.
real.json has the real arm's numbers and how many times each was seen, by its own recordings, and what the simulator gave before anybody had held it against them (commit fa41231).

    uv run agent/fidelity.py
"""
import argparse
import collections
import ctypes
import json
import os
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REAL = Path(__file__).parent / "real.json"
DESKS, STANDS = 4, 4  # and the dominoes that it stands up at each of them


def again(moves):
    """The real arm's moves, by the simulated one: how far apart their joints are on the way (deg), how long it settles then (s), how far the tip still goes in that (mm), and
    what its motors give beyond its weight at 10 and at 90 deg/s (N.m)."""
    import table  # noqa: F401: finds the others
    import hands
    import skills.gripper
    from arm import ARM
    from sim_arm import STALL, SimBus, SimClock
    read, out = hands.read_arm, []
    for k, move in enumerate(moves):
        a, b, t, q = [np.array(move[key]) for key in "abtq"]
        clock = skills.gripper.time = SimClock(True)
        bus, seen = SimBus(clock=clock, start=a, seed=k), []
        arm = hands.Hands(bus, bus.kin, clock)
        arm.pace, arm.kin.lo[4], arm.kin.hi[4] = 1.5, -135, 50
        bus.sync_write("Goal_Position", arm.goals(a))
        clock.sleep(.6)
        began = clock.t

        def reads(bus, reg="Present_Position"):
            got = read(bus, reg)
            if reg == "Present_Position":
                seen.append((clock.t - began, *got, *[bus._get("Present_Load", j) / 1000 * STALL for j in ARM]))
            return got
        hands.read_arm = reads
        arm.run(arm.reach([b]))
        hands.read_arm = read
        T, Q, gives = np.split(np.array(seen), [1, 6], 1)
        T = T[:, 0]
        speed, more = np.gradient(Q, T, axis=0), gives - [arm.kin.gravity(p)[:5] for p in Q]
        big, end = np.abs(b - a) > 8, min(np.searchsorted(T, move["seconds"]), len(T) - 1)
        there = np.array([np.interp(T[:end], t, joint) for joint in q.T]).T
        tip = [arm.kin.fk(Q[i])[0].copy() for i in (end, -1)]
        out.append({f"rubs {v}": (more * np.sign(speed))[(np.abs(speed) > low) & (np.abs(speed) < high)].tolist() for v, low, high in ((10, 5, 15), (90, 80, 100))} | dict(apart=np.sqrt(((Q[:end] - there)[:, big] ** 2).mean()), settles=T[-1] - T[end], drifts=np.linalg.norm(tip[1] - tip[0])))
    return out


def at_the_desk(seed):
    """What the simulated hand and eyes do, at one desk. Every measure as a list."""
    import mujoco
    import pretend
    from kinematics import ARM
    from table import Thing
    from truth import Truth
    out, rng = collections.defaultdict(list), np.random.default_rng(seed)
    kinds = [Thing("domino 1", "white", (50, 25, 8), 200, 0), Thing("domino 2", "white", (50, 25, 8), 60, 240)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as log, pretend.robot_at(lambda rng: kinds, seed, log, left=110) as robot:
        bus, clock, m, d = robot.bus, robot.bus.clock, robot.bus.m, robot.bus.d
        robot.hands.kin.lo[4], robot.hands.kin.hi[4] = -135, 50
        clock.sleep(1)
        robot.closer = lambda thing: thing  # it is told where the domino lies
        T, loads = Truth(robot), []

        def put(name, x, y, z, turn, tilt=0):
            i, c, s = m.jnt_qposadr[m.body_jntadr[bus.at[name]]], *[f(np.radians(turn) / 2) for f in (np.cos, np.sin)]
            mujoco.mju_mulQuat(d.qpos[i + 3:i + 7], np.array([c, 0, 0, s]), np.array([np.cos(np.radians(tilt) / 2), 0, np.sin(np.radians(tilt) / 2), 0]))
            d.qpos[i:i + 3] = (np.array([x, y, z]) + bus.kin.origin) / 1000
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)

        def watch(_):
            T.look(_)
            loads.append((clock.t, abs(bus._get("Present_Load", "gripper")) / 10 * robot.hands.grip.closed))
        bus.watch = watch
        for k in range(STANDS):
            a, far, turn = np.radians(rng.uniform(-10, 40)), rng.uniform(170, 285), rng.uniform(-90, 90)
            x, y = far * np.cos(a), far * np.sin(a)
            put("domino 1", x, y, 4.3, turn)
            robot.run_fresh(f"stand_up('domino', dict(x={x}, y={y}, long=50, wide=25, high=8, turn={turn}, same=180), pol({351 - 18.5 * ((seed + k) % 5)}, 6, 0)[:2], swing=-1, gap=18.5)", True)
            said = "\n".join(robot.said)
            out["wide"] += [int(w) for w in re.findall(r"holding .*?about (\d+) mm", said)]
            for shut, opened in zip(T.grips, T.grips[1:]):
                if shut.shut and "domino 1" in opened.had and T.on_end("domino 1", opened.began):
                    out["sink"] += [int(z) for z in re.findall(r"sink: (-?\d+) mm", said)[-1:]]
                    out["load"].append(max(load for t, load in loads if shut.began < t < shut.when + 1))
            T.grips.clear()
            robot.run_fresh("stow()", True)
        put("domino 1", 230, 0, 4.3, 30)
        clock.sleep(.5)
        robot.hands.low = -np.inf  # or it goes by the last picture, as it has touched nothing since
        seen = lambda **how: [(o["x"], o["y"]) for o in robot.outlines("domino", **how) if np.hypot(o["x"] - 230, o["y"]) < 60]
        there = seen()[0]  # by the desk's camera
        for roll in (-130, -45, 0, 40):
            robot.reach(230, 0, 130, 0, roll)
            robot.arrive()
            out["turned"] += [np.hypot(*np.subtract(place, there)) for place in seen(wrist=True)]
        put("domino 1", 335, 35, 25.2, 6, 90)
        clock.sleep(.5)
        out["overlooked"] = [100 * bool(robot.names.overlooked()) for _ in range(500)] if hasattr(robot.names, "overlooked") else [0]
        robot.names.overlooked = set
        for far in (293, 288):
            robot.reach(far, 30, 130)
            robot.arrive()
            began = clock.t
            stands = [o for o in robot.outlines("domino", wrist=True) if np.hypot(o["x"] - 335, o["y"] - 35) < 25]
            out["glance"].append(clock.t - began)
            out["looks"] += [max(o["long"], o["wide"]) for o in stands]
        began = clock.t
        robot.names.look(robot.camera(), robot.eye)
        out["desk look"].append(clock.t - began)
        still = [[bus._get("Present_Position", j) for j in ARM] for _ in range(2000)]
        out["wavers"] = (100 * (np.diff(still, axis=0) != 0).ravel()).tolist()
        roll, torn, turns = 4, 0, 20000
        for k in range(turns):  # back and forth over a multiple of 256 steps
            bus.before[roll], bus.seen[roll] = [bus.true[roll] + (256 * 4 + s - bus._raw("wrist_roll", bus.true[roll])) * 360 / 4095 for s in ((-1, 1) if k % 2 else (1, -1))]
            torn += abs(bus._get("Present_Position", "wrist_roll") - 1024) > 100
        out["torn"].append(1000 * torn / turns)
    return dict(out)


def measured(at_once):
    """{key: the simulator's number}, as in real.json."""
    real = json.loads(REAL.read_text("utf-8"))
    parts = [real["moves"][k::DESKS] for k in range(DESKS)]
    with ProcessPoolExecutor(at_once) as pool:
        moves, desks = pool.map(again, parts), pool.map(at_the_desk, range(1, DESKS + 1))
        came = [(move["held back"], got) for part, gots in zip(parts, moves) for move, got in zip(part, gots)]
        out = {f"{key}, held back" if back else key: middle([got[key] for was, got in came if was == back]) for back in (False, True) for key, middle in (("apart", np.mean), ("settles", np.median), ("drifts", np.median))}
        lists = collections.defaultdict(list)
        for desk in desks:
            for key, values in desk.items():
                lists[key] += values
        for key in ("rubs 10", "rubs 90"):
            lists[key] = [v for _, got in came for v in got[key]]
    return real, out | {key: float((np.median if key in ("sink", "wide", "looks", "rubs 10", "rubs 90") else np.mean)(values)) for key, values in lists.items() if values}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--at-once", type=int, default=4, help="how many simulators. Each takes 1 GB")
    ap.add_argument("--json", action="store_true", help="only the simulator's numbers")
    args = ap.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal, and so are the simulators
    began = time.time()
    real, now = measured(args.at_once)
    if args.json:
        return print(json.dumps(now))
    show = lambda v: "-" if v is None else f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"
    print(f"{'':78}{'real':>8}{'times':>8}{'before':>8}{'now':>8}")
    for key, what, value, n, before in real["rows"]:
        print(f"{what:78}{show(value):>8}{n:>8}{show(before):>8}{show(now.get(key)):>8}")
    for line in real["orders"]:
        print(line)
    print(f"{time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
