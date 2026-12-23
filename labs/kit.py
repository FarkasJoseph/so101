"""What every lab is made of: the arm, or a simulated one, a page to watch it on, bets sealed before anything moves, and
ways to teach, play and measure.

    with kit.Lab(__doc__) as lab:
        guess = lab.bet("How far off will it land?", "mm")
        ...

Every lab takes the same options:

    --sim         a simulated arm. Try each lab this way first
    --solution    use the worked answers in place of yours
    --fast        with --sim: nobody waits and the bets are made for you. How the labs are tested
    --seed 1      another simulated arm, with its own errors
    --no-view     without the page at http://localhost:8011, which --fast leaves out unless you add --view
    --id, --port  which arm, as for the other scripts

On the real arm: nothing moves before you press Enter, every path is checked first against the desk and the arm itself,
and Ctrl+C stops it where it is, holding.
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent))
import arm  # noqa: E402
from arm import ARM, MOTORS  # noqa: E402
from kinematics import Kinematics  # noqa: E402
from skills.compliant import SERVO_NM, compliant  # noqa: E402

HZ = 50
NOTES = ROOT / "notes"  # his bets and results, one file a lab
LOW_MM, SELF_MM = 8, 5  # a path keeps the arm this far off the desk, and its parts this far apart
JUMP_DEG = 4  # a path has to start this near where the arm is


class Nobody:
    """Stands in for the page when it is off: takes any call and does nothing."""

    def __getattr__(self, _):
        return lambda *a, **k: None


class Lab:
    def __init__(self, doc, start=(0, -60, 45, 60, 0), **sim):
        """start: the pose to begin from (deg). sim: what the simulated arm needs, as for sim_arm.SimBus."""
        ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
        for flag in ("--sim", "--solution", "--fast", "--view", "--no-view"):
            ap.add_argument(flag, action="store_true")
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--id", default="makecu")
        ap.add_argument("--port")
        self.args = a = ap.parse_args()
        self.name, self.start, self.sim_options = Path(sys.argv[0]).stem, np.array(start, float), sim
        self.fast, self.sim, self.solution = a.fast, a.sim or a.fast, a.solution or a.fast
        self.notes, self.kin, self.bus, self.clock, self.home = {}, Kinematics.load(a.id), None, time, None
        self.view = Nobody()
        print(doc.strip() + "\n")

    def __enter__(self):
        if self.sim:
            import sim_arm
            self.clock = arm.time = sim_arm.SimClock(self.fast)
            self.bus = sim_arm.SimBus(self.args.id, self.clock, self.start, seed=self.args.seed, **self.sim_options)
        if self.args.view or not (self.args.no_view or self.fast):
            import view
            self.view = view.View(self.kin)
            self.view.show(self.start)
            print(f"Watch at {self.view.url}\n")
        return self

    def __exit__(self, kind, e, _):
        self.save()
        if self.bus is None or self.sim:
            return False
        if kind:
            print(f"\nStopped: {kind.__name__} {e}".rstrip() + ". The arm holds where it is.")
        if any(self.bus.sync_read("Torque_Enable", num_retry=3).values()):
            input("Support the arm, then press Enter: it goes limp. ")
        self.bus.disable_torque(num_retry=3)
        self.bus.disconnect(disable_torque=False)
        return kind is KeyboardInterrupt

    # --- talking to you ---

    def say(self, *text):
        print(*text, flush=True)

    def ready(self, text, then="Enter when done."):
        """Something for you to do, then Enter."""
        print(f"\n>> {text}", flush=True)
        if not self.fast:
            input(f"   {then} ")

    def bet(self, question, unit="", guess=0):
        """Your prediction, written down before anything moves: a number, or with unit=None anything you type. If the unit says
        "0 to 4", the number has to be in there."""
        between = re.search(r"(-?\d+) to (\d+)", unit or "")
        low, high = map(float, between.groups()) if between else (-np.inf, np.inf)
        while True:
            typed = str(guess) if self.fast else input(f"\nBET  {question} {f'[{unit}] ' if unit else ''}")
            try:
                value = typed if unit is None else float(typed.strip(" %"))
                if unit is None or low <= value <= high:
                    break
            except ValueError:
                pass
            print(f"   A number, please{f', {between[0]}' if between else ''}.")
        self.notes.setdefault("bets", {})[question] = value
        return value

    def reveal(self, rows, head=("", "you said", "it was")):
        """A table of (what, bet, outcome) rows."""
        cell = lambda x: f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x)
        rows = [head] + [[cell(x) for x in r] for r in rows]
        wide = [max(len(r[i]) for r in rows) for i in range(len(head))]
        print()
        for r in rows:
            print("  " + "   ".join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(r, wide))))
        self.notes["results"] = self.notes.get("results", []) + rows[1:]

    def quiz(self, *cards):
        """(question, answer, when the lecture says it) cards. Answer out loud before you turn one over."""
        print("\nBefore you close this. Answer each out loud, then press Enter to turn it over.")
        for q, a, at in cards:
            print(f"\n? {q}")
            if not self.fast:
                input("  ... ")
            print(f"  {a}  [lecture {at}]")

    def save(self):
        if self.notes and not self.fast:
            NOTES.mkdir(exist_ok=True)
            with open(NOTES / f"{self.name}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M"), "sim": self.sim, **self.notes}, default=float) + "\n")

    def yours(self, mine, worked, *cases, close=1e-6):
        """Your function if it gives what the worked one does on `cases` (tuples of arguments), else says where it
        differs and stops. With --solution, the worked one."""
        if self.solution:
            return lambda *a: np.asarray(worked(*a))
        copies = lambda args: [x.copy() if isinstance(x, (np.ndarray, list)) else x for x in args]  # so your x += 1 changes nothing here
        for case in cases:
            try:
                got = mine(*copies(case))
            except NotImplementedError:
                raise SystemExit(f"Your turn: write {mine.__name__}() in {self.name}.py, line {mine.__code__.co_firstlineno}. "
                                 "Stuck? --solution runs the lab with the worked answer, at the bottom of the file.")
            want = worked(*case)
            same = got is not None and np.shape(got) == np.shape(want) and np.allclose(np.asarray(got, float), np.asarray(want, float), atol=close)
            if not same:
                with np.printoptions(precision=4, suppress=True):
                    case = ", ".join(x.__name__ if callable(x) else str(x) for x in case)
                    raise SystemExit(f"{mine.__name__}({case}) gave\n{np.asarray(got)}\nand should give\n{np.asarray(want)}")
        print(f"{mine.__name__}() is right.")
        return lambda *a: np.asarray(mine(*copies(a)))  # a list will do as well as an array

    # --- the arm ---

    def on(self):
        """Opens the arm if it isn't, turns torque on where it is, and eases to the starting pose."""
        if self.bus is None:
            self.ready("Put the arm in its rest pose and clear the space around it. It is about to move.")
            try:
                self.bus = arm.open_arm(self.args.port, self.args.id)
            except (OSError, SystemExit) as e:
                raise SystemExit(f"Can't open the arm: {e}\nIf keys.py is running, stop it: only one program can talk to the arm. "
                                 "If it ran since the last lab, let it put the gripper's limits back:  uv run keys.py --release")
        arm.torque_on(self.bus)
        self.go(self.start)

    def hold(self):
        """Stay right here: every joint's goal becomes where it is now."""
        arm.torque_on(self.bus)

    def off(self, joints=ARM):
        """Torque off on these joints: hold the arm first."""
        if not self.sim:
            self.ready("Hold the arm: " + ("it goes limp." if len(joints) > 3 else f"only {' and '.join(joints)} will be loose."))
        self.bus.disable_torque(list(joints), num_retry=3)

    def q(self):
        """Joint readings now (deg)."""
        q = arm.read_arm(self.bus)
        self.view.show(q, self.bus)
        return q

    def pose(self, x, y, z, pitch=90, near=None):
        """Joint angles for the tip at (x, y, z) mm: from the desk under the shoulder's axis, x ahead, y left, z up."""
        q, off = self.kin.ik([x, y, z], pitch, self.start if near is None else near)
        if off > 1:
            raise ValueError(f"({x:.0f}, {y:.0f}, {z:.0f}) is {off:.0f} mm out of reach")
        return q

    def tip(self, q=None):
        """Where the tip is by the arm's own maths (mm)."""
        return self.kin.fk(self.q() if q is None else q)[0]

    def sag(self, q):
        """How far each joint hangs under the arm's weight at q (deg): add it to a goal to hold there."""
        return self.kin.gravity(q) / SERVO_NM

    def go(self, q, seconds=None, lift=True, low=LOW_MM):
        """To these joint angles, smoothly, together. lift: allows for the arm's weight."""
        here, q = arm.read_arm(self.bus, "Goal_Position"), np.asarray(q, float)
        if lift:
            q = q + self.sag(q)
        n = max(2, round((seconds or np.abs(q - here).max() / arm.SPEED * 1.2) * HZ))
        s = .5 - .5 * np.cos(np.pi * np.linspace(0, 1, n))[:, None]
        return self.play(here + (q - here) * s, low=low)

    def play(self, path, hz=HZ, fastest=90, low=LOW_MM, each=None):
        """Sends each row of path (deg, ARM order) in turn, `hz` a second, and returns the readings, one row for each.
        Refuses a path that is too fast, starts somewhere else, or comes too near a joint's end, the desk or the arm
        itself. each(k, q) is called with every reading, and the path ends early if it returns True."""
        half, path = np.array([arm.half_range(self.bus, j) for j in ARM]), np.atleast_2d(np.asarray(path, float))
        past = (np.abs(path) - half).max(0)
        if (past > np.maximum(1, np.abs(path[0]) - half)).any():  # it may start past the end of a joint, not go there
            raise ValueError(f"the path takes {ARM[past.argmax()]} {past.max():.0f} deg past its range")
        path = np.clip(path, -half, half)
        here = arm.read_arm(self.bus, "Goal_Position")
        if (jump := np.abs(path[0] - here).max()) > JUMP_DEG:
            raise ValueError(f"the path starts {jump:.0f} deg from where the arm is: go() there first")
        if len(path) > 1 and (speed := np.abs(np.diff(path, axis=0)).max() * hz) > fastest:
            raise ValueError(f"the path asks for {speed:.0f} deg/s, more than {fastest}")
        looks = 1 + math.ceil(np.abs(np.diff(path, axis=0)).sum(0).max() / 4)  # one for every 4 degrees of travel
        apart, height = np.array([self.kin.clearance(q) for q in (here, *path[np.linspace(0, len(path) - 1, looks).astype(int)])]).T
        least = lambda limit, now: limit if now > limit else now - 1  # it may start too near, but not get nearer
        if height.min() < least(low, height[0]):
            raise ValueError(f"the path comes {height.min():.0f} mm from the desk")
        if apart.min() < least(SELF_MM, apart[0]):
            raise ValueError("the arm would hit itself")
        out, tick = [], self.clock.perf_counter()
        for k, goal in enumerate(path):
            self.bus.sync_write("Goal_Position", dict(zip(ARM, goal)))
            tick = max(tick + 1 / hz, self.clock.perf_counter())  # a late tick isn't made up for: that would jerk the arm
            self.clock.sleep(max(0.0, tick - self.clock.perf_counter()))
            out.append(arm.read_arm(self.bus))
            if k % 2 == 0:
                self.view.show(out[-1], self.bus)
            if each and each(k, out[-1]):
                break
        return np.array(out)

    def wait(self, seconds):
        self.clock.sleep(seconds)

    def press(self, q, lift=12, deeper=8, feel=1.3):
        """Pokes the desk at q: over it, the shoulder raised `lift` deg, then down until it feels the desk, and up again.
        The desk is felt as the shoulder falling `feel` deg behind its goal, about 3 N. It stops `deeper` deg past q if
        nothing is there. Returns the reading at the touch, or None."""
        q = np.asarray(q, float)
        up = q - [0, lift, 0, 0, 0]
        self.go(up, low=-20)
        path = (q + self.sag(q))[None] + np.linspace(-lift, deeper, round((lift + deeper) / 12 * HZ))[:, None] * [0, 1, 0, 0, 0]
        behind, touch = [], None
        for k, goal in enumerate(path):
            now = self.play(goal, low=-40)[0]
            behind.append(goal[1] - now[1])
            if k > 15 and behind[-1] > np.median(behind[5:15]) + feel:
                touch = now
                break
        self.wait(.2)
        self.play(np.linspace(arm.read_arm(self.bus, "Goal_Position"), up + self.sag(up), HZ), low=-40)
        return touch

    def grip(self, percent, seconds=None):
        """The gripper, % open. Takes a second, or longer if it has far to go."""
        now = self.bus.sync_read("Goal_Position", ["gripper"], num_retry=3)["gripper"]
        seconds = seconds or max(1, abs(percent - now) / 60)
        for s in np.linspace(0, 1, max(2, round(seconds * HZ)))[1:]:
            self.bus.sync_write("Goal_Position", {"gripper": now + (percent - now) * s})
            self.clock.sleep(1 / HZ)

    # --- your hands, or in sim somebody else's ---

    def teach(self, text, sim, limp=ARM):
        """You take the limp arm somewhere and press Enter: the joint readings there. sim: where the simulated hand takes
        it (deg), or a function of the simulated arm that gives it."""
        self.off(limp) if any(self.bus.sync_read("Torque_Enable", list(limp), num_retry=3).values()) else None
        if self.sim:
            import sim_arm
            sim = sim(self.bus) if callable(sim) else sim
            here = arm.read_arm(self.bus)
            seconds = max(.5, np.abs(np.asarray(sim) - here).max() / 60)
            self.say(f"\n>> {text}   (simulated hand)")
            self.bus.hand = sim_arm.leading([here, sim], seconds, wobble=.15, seed=len(self.notes))
            self.wait(seconds + .5)
            q, self.bus.hand = self.q(), None
            return q
        self.ready(text)
        return self.q()

    def record(self, text, seconds, sim, hz=HZ, each=None):
        """You lead the arm around for `seconds` while it carries its own weight: (times, readings). sim: the path the
        simulated hand takes (rows of deg), done half a second before the end, or a function of the time and the readings
        that gives its pull (N.m). each(t, q) is called with every reading."""
        import sim_arm
        arm.torque_on(self.bus)
        if self.sim:
            self.say(f"\n>> {text}   (simulated hand)")
        else:
            self.ready(f"{text} You have {seconds:.0f} s. Take hold of it now.", "Enter to start.")
        skill, out, times, every = compliant(self.bus, self.kin), [], [], round(100 / hz)
        if self.sim:
            self.bus.hand = sim if callable(sim) else sim_arm.leading(sim, seconds - .5, wobble=.3)
        began = tick = self.clock.perf_counter()
        for k in range(round(seconds * 100)):
            if goals := next(skill):
                self.bus.sync_write("Goal_Position", goals)
            if k % every == 0:
                q = arm.read_arm(self.bus)
                times.append(self.clock.perf_counter() - began)
                out.append(q)
                if len(out) % 2:
                    self.view.show(q, self.bus)
                if each:
                    each(times[-1], q)
            tick += .01
            self.clock.sleep(max(0.0, tick - self.clock.perf_counter()))
        if self.sim:
            self.bus.hand = None
        arm.torque_on(self.bus)
        self.say("   Got it. You can let go.")
        return np.array(times), np.array(out)

    def measure(self, text, sim, unit="mm"):
        """A number you read off a ruler. sim: what it would be, or a function of the simulated arm that gives it."""
        if self.sim:
            sim = sim(self.bus) if callable(sim) else sim
            self.say(f"   {text}: {sim:.1f} {unit}")
            return float(sim)
        while True:
            try:
                return float(input(f"   {text} [{unit}]: "))
            except ValueError:
                print("   A number, please.")

    def ask(self, text, sim, choices=None):
        """Anything else you type. sim: what is answered for you in --fast, or a function of the simulated arm that gives it."""
        while True:
            typed = str(sim(self.bus) if callable(sim) else sim) if self.fast else input(f"\n?  {text} ").strip()
            print(f"\n?  {text} {typed}") if self.fast else None
            if not choices or typed in list(choices):
                return typed
            print("   One of", ", ".join(choices))


def smooth(a, b, seconds, hz=HZ):
    """Rows from pose a to pose b, starting and ending at rest (a quintic)."""
    s = np.linspace(0, 1, max(2, round(seconds * hz)))[:, None]
    return np.asarray(a) + (np.asarray(b, float) - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
