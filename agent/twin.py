"""The arm's imagination: a copy of its desk with physics in it, where a program runs before the arm does it, about eight times as fast. It says how that goes: what the jaws get hold of,
what tips over and what touched it then, how hard the fingers press on it, where it all ends up, and in pictures from the side.

    uv run --project vla agent/twin.py      for each line of JSON with one desk and one program it answers with a line: brain.py's Imagination has some of these running

A thing is as large there as the list says. What it is made of, shape() can have said: else it is a box, evenly heavy. How smooth and how heavy it is nobody knows, so this is a guess, but one that
knows where the arm can get to, and that things fall.
"""
import base64
import contextlib
import gc
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import cv2
import mujoco
import numpy as np
from mujoco.rendering.classic import gl_context
from scipy.spatial.transform import Rotation

import pretend  # before the others: it sees to it that they do without the networks
import eyes
import plan
import table
from arm import MOTORS
from hands import FINGER
from record import solid
from sight import BASE, SHAPE
from table import RGB, Thing

pretend.SET = pretend.OFF = 0  # it knows where its cameras are
pretend.Outlines.look = lambda self, im, eye: None  # it doesn't look, it knows: see survey()
pretend.Robot.film = pretend.Robot.remember = lambda self: None  # they go on for ever, and would keep each desk in memory
table.Table.sees = False  # what would draw the pictures takes 0.3 GB
CUP = np.c_[(0, 0, -1), (0, 1, 0), (1, 0, 0)]  # table.py builds a cup upright: from there to how solid() turns things, with the first column from its foot to its top
LONGEST = 60  # s of the arm's time
EVERY = .05  # s of that between two notes of where everything is
TIPS = 12  # deg off upright: from there on a thing is tipping over
PINCH = 10  # mm: with the two fingers no further apart than that they have a wall between them. Else it has to bend
FINGERS = "finger_fixed", "finger_fixed_back", "finger_moving", "finger_moving_back"
FRAMES, ACROSS, SMALL = 32, 8, (384, 216)  # the page's film: how many moments of it, how many of them side by side, and how large each
SHINE = .35, .75, 1, 1  # what clear plastic looks like there
TALL, FROM = .24, 3  # m that a picture shows from top to bottom, and from how far off: so there is hardly any perspective in it


def parts(t):
    """What a thing is made of, from its foot to its top: [(round or square, how wide, how high, how long)] in mm."""
    if t.get("parts"):
        return [tuple(p) for p in t["parts"]]
    return [("square", t["wide"], t["high"], t["long"])]


def calibrated(robot, bent, rng, work_out=pretend.calibrate):
    """The same each time, and working it out takes a second."""
    here = Path(__file__).parents[1] / "calibration"
    file = Path(tempfile.gettempdir()) / f"so101_twin_{sum(f.stat().st_mtime for f in here.glob('*.json')):.0f}.json"
    if not file.exists():
        work_out(robot, bent, rng)
        file.write_text(json.dumps(dict(camera=[*robot.eye.camera], desk=[*robot.hands.desk], size=robot.eye.size, sits=robot.sits), default=float))
    was = json.loads(file.read_text())
    robot.eye, robot.sits, robot.hands.desk = eyes.Eye(was["camera"], was["desk"], was["size"]), was["sits"], np.array(was["desk"])


pretend.calibrate = calibrated


plan.HANGS = np.load(Path(__file__).with_name("hangs.npy"))


class Window(gl_context.GLContext):
    """The same hidden window for one desk after the other. To open one takes a second or two."""
    open = None

    def __init__(self, wide, high):
        if not Window.open:
            super().__init__(wide, high)
            Window.open = self._context
        self._context = Window.open

    def free(self):
        self._context = None


gl_context.GLContext = Window
OURS = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def moves_of(folder):
    """The arm's moves, in a folder where a program may write some of them anew. Only what has changed since the last desk is copied: all of them take a second."""
    (ours := Path(OURS.name) / "moves").mkdir(exist_ok=True)
    there, here = [{f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in os.scandir(where) if f.is_file()} for where in (folder, ours)]
    for name in here.keys() - there.keys():
        (ours / name).unlink()
    for name in there:
        if here.get(name) != there[name]:
            shutil.copy2(Path(folder) / name, ours / name)
    return ours


class Twin:
    def __init__(self, state):
        """state: what the server's belief() says. inside: what the cup holds, if that is something else than most of the desk's things. For learn.py also off: by how much the list
        is wrong about each thing (mm, mm, deg), smooth and heavy: how rough and how heavy all of it is, 1 for the usual, and skill: {name: source} of a move that is to be tried."""
        self.names, things = {}, []
        for n, t in state["things"].items():
            name = f"{t['name'] or 'thing'} {n}"
            self.names[int(n)] = name
            if t.get("tipped") or t.get("hollow"):
                things.append(Thing(name, "white", (t["wide"], t["wide"], t["long"]), t["x"], t["y"], shape="cup"))
            elif t.get("open"):
                things.append(Thing(name, "white", (t["wide"], t["wide"], t["high"]), t["x"], t["y"], shape="cup"))
                kinds = [o for o in state["things"].values() if not o.get("open") and o["name"] and o["long"] < .8 * t["wide"]]
                like = state.get("inside") or max(kinds, key=lambda o: sum(k["name"] == o["name"] for k in kinds), default=dict(name="domino", long=48, wide=25, high=9))
                many = int(t.get("holds") or 0)
                size = min(like["long"], .5 * t["wide"]), min(like["wide"], .3 * t["wide"]), min(like["high"], (t["high"] - 10) / max(many, 1) - 1)  # so that they don't stick in one another or in the cup
                for k in range(many):
                    m = 1000 + 10 * int(n) + k
                    self.names[m] = f"{like['name']} {m}"
                    things.append(Thing(self.names[m], "white", size, t["x"], t["y"], 57 * k, 5 + size[2] / 2 + (size[2] + 1) * k))
            else:
                things.append(self.thing(name, t))
        for k, t in enumerate(state.get("held", [])):
            self.names[2000 + k] = f"{t['name'] or 'thing'} {2000 + k}"
            things.append(self.thing(self.names[2000 + k], t))
        self.log = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.moves = state.get("moves")  # where the arm keeps what it has learnt
        self.context = pretend.robot_at(lambda rng: things, 0, self.log.name, left=110, moves=self.moves and moves_of(self.moves))
        self.robot = r = self.context.__enter__()
        self.bus, self.kin = r.bus, r.hands.kin
        self.eye = eyes.Eye(table.calibrated()[0], [0, 0, 0], r.eye.size)  # the camera above the desk as it really stands in the copy. r.eye is what the arm makes of it, see there()
        self.kin.lo[0], self.kin.hi[0], self.kin.lo[4], self.kin.hi[4] = -110, 65, -135, 50
        self.truth = {n: t for n, t in state["things"].items()}
        self.shaped = {int(n) for n, t in state["things"].items() if t.get("parts")} | {2000 + k for k, t in enumerate(state.get("held", [])) if t.get("parts")}  # somebody has said what they are made of
        self.called = {n: n for n in self.names}  # by which number the list has it now: what the arm lets go of gets a new one
        r.known = self.true
        r.room, self.free = self.room, state.get("bare")
        r.survey, r.leans, r.ring, r.closer, r.outlines, r.outline = self.survey, self.leans, self.ring, self.closer, self.outlines, lambda name, at=None, wrist=False: self.outlines(name, at=at)[0]
        r.named, r.learnt, r.tall, r.notebook = lambda *a: None, lambda *a: False, lambda *a: 0, lambda *a, **k: ""
        r.shaped, r.expects, r.sees = lambda *a: None, lambda *a: None, lambda *a: r.say("sees: in your imagination that always says yes") or True
        r.names.wake, r.names.by_hand, r.by_word = lambda: None, lambda *a: None, self.by_word
        r.desk.went.extend(state.get("went", []))
        r.defined, r.worked_out = dict(state.get("defined", {})), dict(state.get("known", {}))
        for name, code in state.get("skill", {}).items():
            (r.moves / f"{name}.py").write_text(code, "utf-8")
        m, d = self.bus.m, self.bus.d
        touching = [m.geom(k).id for k in ("desk", *FINGERS)]  # all of it, for the rougher of two is what counts
        m.geom_friction[np.isin(m.geom_bodyid, [self.bus.at[name] for name in self.names.values()]) | np.isin(np.arange(m.ngeom), touching), 0] *= state.get("smooth", 1)
        for name in self.names.values():
            m.body_mass[self.bus.at[name]] *= state.get("heavy", 1)
            m.body_inertia[self.bus.at[name]] *= state.get("heavy", 1)
        q = d.qpos.copy()
        mujoco.mj_setConst(m, d)
        d.qpos[:] = q
        for n, t in state["things"].items():
            x, y, more = state.get("off", {}).get(n, (0, 0, 0))
            if t.get("open") and not t.get("inhand"):  # with all that is in it
                for k in {int(n), *range(1000 + 10 * int(n), 1010 + 10 * int(n))} & {*self.names}:
                    q = m.jnt_qposadr[m.body_jntadr[self.bus.at[self.names[k]]]]
                    d.qpos[q:q + 2] += (self.there(t["x"] + x, t["y"] + y) - (t["x"], t["y"])) / 1000
            elif not t.get("inhand"):
                turn, up = solid(t | dict(turn=t["turn"] + more))
                self.put(self.names[int(n)], [*self.there(t["x"] + x, t["y"] + y, t.get("stands") and not t.get("hollow")), t.get("foot", 0) + up + .3], turn)
        q = np.array(state["joints"], float)
        inhand = {2000 + k: t for k, t in enumerate(state.get("held", [])) if t.get("inhand")} | {int(n): t for n, t in state["things"].items() if t.get("inhand")}
        d.qpos[self.bus.j[:5]], d.qpos[self.bus.j[5]] = np.radians(q + self.bus.true), (state["wide"] + 8 * bool(inhand) - 14.5) / 73
        d.qvel[:] = 0
        self.bus.goal = {i: self.bus._raw(i) for i in MOTORS}
        self.bus.seen = np.degrees(d.qpos[self.bus.j])
        mujoco.mj_forward(m, d)
        r.out = self.bus.clock.perf_counter()
        r.desk.things = {int(n): t | dict(well=t.get("well") and self.bus.clock.perf_counter()) for n, t in state["things"].items()}
        r.desk.n, r.desk.ever = max([state.get("n", 0), *map(int, state["things"])]), dict(r.desk.things)
        if inhand:
            self.grip(inhand, state["wide"])
            r.desk.held = [dict(t) for t in state.get("held", [])]
        self.settle()
        self.notes, self.last, self.hardest = [], -1, {}
        for name in table.AROUND:  # in its pictures they would stand in front of what it wants to see
            m.geom(name).rgba[3] = .12
        self.fingers = {m.geom(k).id: f"{k.split('_')[1]} finger" for k in FINGERS} | {g: "wrist camera's cable" for g in range(m.ngeom) if m.geom(g).name.startswith("cable")}
        self.body = {i: n for n, name in self.names.items() for i in [self.bus.at[name]]}

    def settle(self):
        """The list is some mm wrong, so things overlap in it, and physics would throw them apart. Here they only slip out of each other. What would be inside of something that stands around the desk lies on that or
        leans on it: it stays there, and nothing feels it."""
        m, d = self.bus.m, self.bus.d
        around, mine = [m.geom(name).id for name in table.AROUND], [self.bus.at[name] for name in self.names.values()]
        for pair in d.contact.geom:
            if {*pair} & {*around}:
                for b in {*m.geom_bodyid[pair]} & {*mine}:
                    m.geom_contype[m.geom_bodyid == b] = m.geom_conaffinity[m.geom_bodyid == b] = 0
                    d.xfrc_applied[b, 2] = m.body_mass[b] * 9.81
        free = np.concatenate([np.arange(6) + m.jnt_dofadr[m.body_jntadr[b]] for b in mine] or [[]]).astype(int)
        for _ in range(75):
            self.bus.clock.sleep(.004)
            d.qvel[free] = 0

    def there(self, x, y, stands=False):
        """Where a place of the list really is. The arm hangs and is a little askew, and its cameras have learnt places from its own hand: so the list is off in the same way as the hand that
        points down. What stands it sees where the level hand has put it, but for desk.astray()."""
        if stands:
            return np.array([x, y]) * (1 - self.robot.desk.astray() / np.hypot(x, y)) + plan.hangs(x, y, 90)
        return self.eye.place(self.robot.eye.pixel([x, y, eyes.level(self.robot.eye.desk, x, y)]))

    def listed(self, p, stands=False):
        """The other way round: what the arm calls that place."""
        if stands:
            q = np.array(p[:2]) - plan.hangs(*p[:2], 90)
            return [float(v) for v in q * (1 + self.robot.desk.astray() / np.hypot(*q))]
        return [float(v) for v in self.robot.eye.place(self.eye.pixel([p[0], p[1], 0]))]

    def thing(self, name, t):
        color = next((c for c in RGB if c in (t["name"] or "").split()), "pink" if "eraser" in (t["name"] or "") else "white")
        made = Thing(name, color, (t["long"], t["wide"], t["high"]), t.get("x", 0), t.get("y", 0), t.get("turn", 0))
        made.parts = parts(t)
        return made

    def put(self, name, at, turn):
        m, d, b = self.bus.m, self.bus.d, self.bus.at[name]
        turn = turn @ CUP if self.bus.named[name].shape == "cup" else turn
        q, v = m.jnt_qposadr[m.body_jntadr[b]], m.jnt_dofadr[m.body_jntadr[b]]
        d.qpos[q:q + 3], d.qpos[q + 3:q + 7], d.qvel[v:v + 6] = (np.array(at, float) + self.kin.origin) / 1000, Rotation.from_matrix(turn).as_quat(scalar_first=True), 0

    def grip(self, inhand, wide):
        """What it holds is between the jaws as it was taken, and they close on it before anything can fall."""
        m, d, hands = self.bus.m, self.bus.d, self.robot.hands
        gravity, m.opt.gravity[:] = m.opt.gravity.copy(), 0
        R = d.xmat[self.bus.jaws].reshape(3, 3).copy()
        p = self.bus.tip() + (wide / 2 + FINGER) * R[:, 0]
        for n, t in inhand.items():
            at, turn = [np.array(v) for v in t["inhand"]]
            self.put(self.names[n], p + R @ at, R @ turn)
        mujoco.mj_forward(m, d)
        hands.run(hands.clamp())
        hands.thin = any(t.get("tipped") for t in inhand.values())
        m.opt.gravity[:] = gravity
        hands.holding()

    # --- what the arm's cameras would tell it, only right ---

    def by_word(self, x, y, name, stands=False):
        if (n := next((n for n, t in self.robot.desk.things.items() if t["name"] == name), None)) is None:
            raise RuntimeError(f"in here is only what was on the list as this began, and no {name}. Have the arm do that name() first, and then imagine")
        return n

    def cup(self, n):
        return self.bus.named[self.names[n]].shape == "cup"

    def pose(self, n):
        """Where its middle is, and how it is turned: the first column points from its foot to its top."""
        b = self.bus.at[self.names[n]]
        R = self.bus.d.xmat[b].reshape(3, 3)
        return self.bus.d.xpos[b] * 1000 - self.kin.origin, R @ CUP.T if self.cup(n) else R

    def known(self, n):
        """That thing as the list has them."""
        p, R = self.pose(n)
        long, wide, high = self.bus.named[self.names[n]].size
        x, y = self.listed(p, abs(R[2, 0]) > .9 and not self.cup(n))
        t = dict(name=pretend.kind(self.names[n]), x=x, y=y, sure=1., whole=True, size=[long, wide, high], beside=[])
        if self.cup(n):
            if R[2, 0] > .9:
                return t | dict(turn=0., long=long, wide=wide, high=high, open=True, rises=0)
            if R[2, 0] > -.9:
                return t | dict(turn=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), long=high, wide=wide, high=wide, tipped=True)
            long, high = high, long
            t["hollow"] = True
        if n in self.shaped:
            t["parts"] = self.bus.named[self.names[n]].parts
        if abs(R[2, 0]) > .9:
            return t | dict(turn=float(np.degrees(np.arctan2(R[1, 1], R[0, 1]))), long=long, wide=wide, high=high, stands=True, top="up" if R[2, 0] > 0 else "down")
        flat, foot = abs(R[2, 2]) > .7, p[2] - np.abs(R[2]) @ (long, wide, high) / 2
        for k in self.names if foot > 4 else ():
            q, Q = self.pose(k)
            if k != n and abs(q[2] + np.abs(Q[2]) @ self.bus.named[self.names[k]].size / 2 - foot) < 4 and np.hypot(*(q - p)[:2]) < 40:
                t |= dict(on=self.called.get(k, k), foot=float(foot))
        return t | dict(turn=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), long=long, wide=wide if flat else high, high=high if flat else wide)

    def true(self):
        """How all of it really is, once it lies still, by the numbers that the list has now and those from the beginning. For Robot.kept()."""
        self.bus.clock.sleep(.5)
        touch, out = self.touched(), {}
        for n in self.names:
            t = self.known(n) | dict(held={"fixed finger", "moving finger"} <= touch.get(n, set()), pressed=self.hardest.get(n, (0,))[0])
            out |= {n: t, self.called[n]: t} | ({"held": t} if t["held"] else {})
        return out

    def touched(self):
        """{number: what touches it: the fingers, the arm, or another number}"""
        d, m, out = self.bus.d, self.bus.m, {}
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if (n := self.body.get(m.geom_bodyid[a])) is not None:
                    other = m.geom_bodyid[b]
                    what = self.fingers.get(b) or self.body.get(other) or ("desk" if m.geom(b).name == "desk" else "arm" if m.body_rootid[other] == m.body_rootid[self.bus.jaws] else m.geom(b).name or "something")
                    if what != n:
                        out.setdefault(n, set()).add(what)
        return out

    def press(self):
        """Notes how hard the fingers press on each thing right now, if that is more than before: {number: (N, how far apart the two press on it, or None if only one does)}. A wall that is pinched between them
        doesn't have to bend, so that doesn't count."""
        d, m, by, force = self.bus.d, self.bus.m, {}, np.zeros(6)
        for i, c in enumerate(d.contact[:d.ncon]):
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if (n := self.body.get(m.geom_bodyid[a])) is not None and "finger" in self.fingers.get(b, ""):
                    mujoco.mj_contactForce(m, d, i, force)
                    hard, at = by.setdefault(n, {}).get(self.fingers[b], (0, 0))
                    by[n][self.fingers[b]] = hard + force[0], at + force[0] * c.pos
        for n, fingers in by.items():
            hard, places = max(N for N, _ in fingers.values()), [1000 * at / max(N, 1e-6) for N, at in fingers.values()]
            apart = float(np.linalg.norm(places[0] - places[1])) if len(places) == 2 else None
            if hard > self.hardest.get(n, (0,))[0] and not (self.cup(n) and apart is not None and apart < PINCH):
                self.hardest[n] = float(hard), apart

    def survey(self, wrist=True):
        r, (now, touch) = self.robot, (self.bus.clock.perf_counter(), self.touched())
        self.bus.clock.think(.5 if wrist else 2.5)
        cups = {n: p for n in self.names for p, R in [self.pose(n)] if self.cup(n) and R[2, 0] > .9}
        holds, (x, y) = dict.fromkeys(cups, 0), self.listed(self.bus.tip()) if wrist else (0, 0)
        seen = lambda t, was: t | dict(well=now if np.hypot(t["x"] - x, t["y"] - y) < (150 if wrist else 300) else (was or {}).get("well"))
        for k in [k for k in r.desk.things if k not in self.called.values()]:  # let go of since
            near = min((n for n, name in self.names.items() if self.called[n] not in r.desk.things and pretend.kind(name) == r.desk.things[k]["name"]),
                       key=lambda n: np.hypot(*np.subtract(self.listed(self.pose(n)[0]), (r.desk.things[k]["x"], r.desk.things[k]["y"]))), default=None)
            if near is not None:
                self.called[near] = k
        for n, name in self.names.items():
            if self.cup(n):
                r.desk.things[self.called[n]] = seen(self.known(n), r.desk.things.get(self.called[n]))
                continue
            p, _ = self.pose(n)
            inside = next((c for c, at in cups.items() if np.hypot(*(p - at)[:2]) < 42 and abs(p[2] - at[2]) < 45), None)
            if inside is not None:
                holds[inside] += 1
            if inside is not None or {"fixed finger", "moving finger"} <= touch.get(n, set()) and r.hands.held or np.hypot(*p[:2]) > 450:
                r.desk.things.pop(self.called[n], None)
            else:
                r.desk.things[self.called[n]] = seen(self.known(n), r.desk.things.get(self.called[n]))
        for c, k in holds.items():
            r.desk.things[self.called[c]]["holds"] = k

    def leans(self, wide, high, there=None):
        touch = self.touched()
        if there:  # that is where the hand thinks it is
            there = np.array(there[:2]) * (1 + self.robot.desk.astray() / np.hypot(*there[:2]))
        near = [n for n in self.names if (abs(self.pose(n)[1][2, 0]) > .7 and np.hypot(*np.subtract(self.listed(self.pose(n)[0], True), there)) < 20 if there is not None else {"fixed finger", "moving finger"} <= touch.get(n, set()))]
        if not near:
            return None
        p, R = self.pose(near[0])
        a = R[:, np.argmax(np.abs(R[2]))] * np.sign(R[2, np.argmax(np.abs(R[2]))])
        return float(-np.degrees(np.arctan2(a[:2] @ p[:2] / np.hypot(*p[:2]), a[2])))

    def outlines(self, name, wrist=True, at=None):
        self.bus.clock.think(.3)
        x, y = at or self.listed(self.bus.tip())
        found = [(t := self.known(n)) | dict(top_x=t["x"], top_y=t["y"]) for n, own in self.names.items() if (name in (kind := pretend.kind(own), *kind.split()) if name else self.bus.named[own].shape != "cup")]
        return sorted(found, key=lambda t: np.hypot(t["x"] - x, t["y"] - y))

    def room(self, wide, x=220, y=0):
        """An empty place on the desk: by what the arm's last look had found bare, and by the list for all that has moved since."""
        names = self.robot.names
        full = np.zeros(SHAPE, np.uint8) if not self.free else 1 - np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(self.free)), np.uint8))[:SHAPE[0] * SHAPE[1]].reshape(SHAPE)
        for things, more, what in (self.truth, 30, 0), (self.robot.desk.things, 0, 1):
            for t in things.values():
                size = (t["wide"], t["wide"]) if t.get("open") else (t["high"], t["wide"]) if t.get("stands") else (t["long"], t["wide"])
                rows, columns = (cv2.boxPoints(((t["x"], t["y"]), np.add(size, more, dtype=float), t["turn"])) + BASE).T
                cv2.fillConvexPoly(full, np.int32(np.round(np.c_[columns, rows])), what)
        names.eye, names.bare, names.low = self.robot.eye, full == 0, cv2.dilate(full, np.ones((31, 31), np.uint8)) == 0
        return names.room(wide, x, y)

    def closer(self, thing):
        if thing.get("stands"):  # the list says that as well as the copy can know it
            return thing
        near = self.outlines(None, at=(thing["x"], thing["y"]))[0]
        return thing | dict(x=near["x"], y=near["y"], turn=thing["turn"] + (near["turn"] - thing["turn"] + 90) % 180 - 90) if np.hypot(near["x"] - thing["x"], near["y"] - thing["y"]) < 18 else thing

    def ring(self, x, y, wide=91, high=77):
        cups = [self.listed(p) for n in self.names for p, R in [self.pose(n)] if self.cup(n) and R[2, 0] > .9]
        near = min(cups, key=lambda p: np.hypot(p[0] - x, p[1] - y), default=None)
        return None if near is None or np.hypot(near[0] - x, near[1] - y) > 60 else (float(near[0]), float(near[1]))

    # --- the run ---

    def note(self, bus):
        if bus.t - self.last < EVERY:
            return
        self.last = bus.t
        self.press()
        self.notes.append((bus.t, bus.d.qpos.copy(), {n: (*self.pose(n)[0], *self.pose(n)[1][:, 0]) for n in self.names}, self.touched(), self.robot.hands.grip.closed))
        if bus.t > self.ends:
            self.robot.hands.enough = True

    def run(self, program):
        """What came of it: words, a sheet of pictures, and as after what the arm would then take for true, for the next program."""
        r, began = self.robot, self.bus.t
        self.ends, self.last, self.bus.watch = began + LONGEST, -1, self.note
        with contextlib.redirect_stdout(io.StringIO()):
            r.safely(lambda: r.follow(program, stay=True))
        self.bus.clock.sleep(.6)  # until all lies still
        self.bus.watch = None
        said, told = [s for s in r.said], self.story(began)
        self.survey()  # or the list wouldn't know what the program has pushed
        near = getattr(r, "near", None)
        return dict(near=float(near) if isinstance(near, (int, float, np.number)) else None, after=json.loads(r.belief()) | dict(bare=self.free, moves=self.moves), said="\n".join(said)[-3000:], trials=r.trials, story=told[0], ends=self.end(), pressed=self.hard(), poses={n: [self.listed(p, abs(R[2, 0]) > .9 and not self.cup(n)), R.tolist()] for n in self.names for p, R in [self.pose(n)]}, took=round(self.bus.t - began, 1)), told[1]

    def story(self, began):
        """What happened to each thing, and at which moments that was."""
        lines, when, name = [], [], lambda what: self.names.get(what, what) if isinstance(what, int) else f"the {what}"
        for n in self.names:
            held = tips = moved = False
            start = np.array(self.notes[0][2][n])
            for (t0, _, a, ta, _), (t, _, b, tb, shut) in zip(self.notes, self.notes[1:]):
                by, p, s = tb.get(n, set()), np.array(b[n]), t - began
                both = {"fixed finger", "moving finger"} <= by
                if both and shut and not held:
                    held, moved = True, False
                    lines.append((s, f"the jaws have {name(n)}"))
                    when.append(s)
                elif held and not both and not (shut and by & {"fixed finger", "moving finger"}):
                    held, left = False, " and ".join(name(k) for k in sorted(by - {"desk"}, key=str))
                    lines.append((s, (f"{name(n)} slips out of the jaws" if shut else f"they have let go of {name(n)}") + (f", {p[2] - self.half(b[n], n):.0f} mm over the desk" if "desk" not in by else "") + (f". {left} still touches it" if left else "")))
                    when.append(s)
                up = abs(p[5])
                was_up = abs(np.array(a[n])[5])
                if not held and not tips and was_up > np.cos(np.radians(TIPS)) >= up:
                    tips, touching = True, " and ".join(name(k) for k in by - {"desk"}) or "nothing but the desk"
                    way = p[3:5] * np.sign(p[5])
                    out = way @ p[:2] / max(np.hypot(*p[:2]) * np.hypot(*way), 1e-6)
                    lines.append((s, f"{name(n)} tips over {'away from the arm' if out > .7 else 'towards the arm' if out < -.7 else 'sideways'}. Then it touches {touching}"))
                    when.append(s)
                if tips and up < .3:
                    tips = False
                if held:
                    start = p
                elif not moved and not tips and np.hypot(*(p - start)[:2]) > 6 and (up < .9 or self.cup(n)) and by - {"desk"}:
                    moved = True
                    lines.append((s, f"{name(n)} is pushed by {' and '.join(name(k) for k in by - {'desk'})}"))
                    when.append(s)
        lines.sort()
        return [f"{s:.1f} s: {what}" for s, what in lines][:30], when

    def hard(self):
        """In words, how hard the fingers have pressed on things at worst."""
        hollow = lambda n, apart: ", with nothing behind its wall there" if apart is None else f" at two places {apart:.0f} mm apart, so its wall has to bend"
        return ", ".join(f"{self.names[n]} {N:.0f} N" + (hollow(n, apart) if self.cup(n) else "") for n, (N, apart) in self.hardest.items() if N >= 3)

    def half(self, at, n):
        """How far its middle is over the desk if it rests like that."""
        long, wide, high = self.bus.named[self.names[n]].size
        if self.cup(n):
            return high / 2 if abs(at[5]) > .9 else .4 * wide
        return long / 2 if abs(at[5]) > .9 else min(wide, high) / 2

    def end(self):
        out, touch = [], self.touched()
        for n in self.names:
            p, R = self.pose(n)
            t = self.known(n)
            if t.get("open") and p[2] < 60:
                how = "stands"
            elif t.get("tipped") and not {"fixed finger", "moving finger"} <= touch.get(n, set()):
                how = f"lies on its side, its open end towards {t['turn']:.0f} deg"
            elif {"fixed finger", "moving finger"} <= touch.get(n, set()):
                a = R[:, 0]
                how = f"in the jaws, its middle {p[2]:.0f} mm up, " + ("upright, top up" if a[2] > .97 else "upside down" if a[2] < -.97 else f"its top end {np.degrees(np.arcsin(a[2])):.0f} deg above level" if abs(a[2]) > .1 else "level")
            elif t.get("stands"):
                how = f"stands{' upside down' if t['top'] == 'down' else ''}, {np.degrees(np.arccos(min(1, abs(R[2, 0])))):.0f} deg off upright" + "".join(f", touching the {k}" for k in touch.get(n, set()) if isinstance(k, str) and k != "desk")
            elif cup := next((c for c in self.names if c != n and self.cup(c) and np.hypot(*(p - self.pose(c)[0])[:2]) < 42 and p[2] < 90), None):
                how = f"is in {self.names[cup]}"
            elif t.get("on") is not None:
                how = f"lies on number {t['on']}, {t['foot']:.0f} mm up, its top end towards {t['turn']:.0f} deg"
            elif p[2] < 45:
                how = f"lies, its top end towards {t['turn']:.0f} deg"
            else:
                how = f"is {p[2]:.0f} mm up, on something"
            x, y = self.listed(p, abs(R[2, 0]) > .9 and not self.cup(n))
            out.append(f"{self.names[n]}: {how}, at ({x:.0f}, {y:.0f})")
        return out

    def sheet(self, began, when):
        """Six moments from the side, straight on, with the desk and each 5 cm as lines: out from the arm's base is to the right."""
        m, d = self.bus.m, self.bus.d
        last = self.notes[-1][0] - began
        times = sorted(when)[-5:] if len(when) > 5 else sorted(when)
        times = sorted([*times, last, *np.linspace(0, last, 8 - len(times))[1:-1]][:6]) if len(times) < 5 else [*times, last]
        keep, tiles = d.qpos.copy(), []
        for s in times[:6]:
            t, q, *_ = min(self.notes, key=lambda note: abs(note[0] - began - s - .1 * (s < last)))
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            tiles.append(self.tile(t - began))
        d.qpos[:] = keep
        mujoco.mj_forward(m, d)
        while len(tiles) < 6:
            tiles.append(np.full_like(tiles[0], 255))
        return cv2.imencode(".jpg", np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    def film(self, file, began):
        """For the page: the arm and the things as the camera above the desk would see them, at FRAMES moments from beginning to end, side by side in one picture that is see-through elsewhere."""
        m, d, pen, eye, world = self.bus.m, self.bus.d, self.pen, self.bus.m.camera("eye").id, self.bus.m.geom_bodyid == 0
        m.geom_rgba[(m.geom_rgba[:, 3] < .9) & ~world] = SHINE  # clear plastic would hardly be seen
        m.geom_rgba[world, 3] = 0  # the desk is in the real picture
        (wide, tall), times, tiles = SMALL, [note[0] - began for note in self.notes], []
        rect, im, far = mujoco.MjrRect(0, 0, wide, tall), np.zeros((tall, wide, 3), np.uint8), np.zeros((tall, wide), np.float32)
        for s in np.linspace(times[0], times[-1], FRAMES):
            d.qpos[:] = self.notes[min(np.searchsorted(times, s), len(times) - 1)][1]
            mujoco.mj_forward(m, d)
            pen.update_scene(d, eye, self.robot.bus.glass)
            pen.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = pen.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
            mujoco.mjr_render(rect, pen.scene, pen._mjr_context)  # Renderer has no way to ask for the colours and the depth of one picture, and it takes a second for both
            mujoco.mjr_readPixels(im, far, rect, pen._mjr_context)
            shine = im[..., 2] > im[..., 0].astype(int) + 60
            tiles.append(np.dstack([im[..., ::-1], np.where(far > 0, np.where(shine, 130, 255), 0).astype(np.uint8)])[::-1])
        new = Path(file).with_suffix(".new")
        new.write_bytes(cv2.imencode(".webp", np.vstack([np.hstack(tiles[i:i + ACROSS]) for i in range(0, FRAMES, ACROSS)]), [cv2.IMWRITE_WEBP_QUALITY, 70])[1].tobytes())
        new.replace(file)  # the page never gets half of one

    def tile(self, s, size=(480, 360)):
        m, d = self.bus.m, self.bus.d
        if not hasattr(self, "pen"):
            m.vis.global_.fovy, m.vis.quality.shadowsize = 2 * np.degrees(np.arctan(TALL / 2 / FROM)), 1024
            m.vis.global_.offwidth, m.vis.global_.offheight = size
            self.pen, self.camera = mujoco.Renderer(m, size[1], size[0]), mujoco.MjvCamera()
        tip = self.bus.tip()
        out = np.arctan2(tip[1], tip[0])
        middle = np.hypot(*tip[:2])
        self.camera.type, self.camera.distance, self.camera.elevation, self.camera.azimuth = mujoco.mjtCamera.mjCAMERA_FREE, FROM, 0, np.degrees(out) + 90
        self.camera.lookat = (np.r_[tip[:2], 1000 * TALL / 2 - 25] + self.kin.origin) / 1000
        self.pen.update_scene(d, self.camera, self.robot.bus.glass)
        im = self.pen.render()[..., ::-1].copy()
        mm = size[1] / TALL / 1000
        floor = int(size[1] - 25 * mm)
        for z in range(0, 201, 50):
            cv2.line(im, (0, y := int(floor - z * mm)), (size[0], y), (0, 0, 0) if not z else (170, 170, 170), 1)
            cv2.putText(im, f"{z}", (2, y - 3), 0, .4, (0, 0, 0), 1, cv2.LINE_AA)
        for r in range(50, 501, 50):
            if 0 < (x := int(size[0] / 2 + (r - middle) * mm)) < size[0]:
                cv2.line(im, (x, floor - 5), (x, floor + 5), (0, 0, 0), 1)
                cv2.putText(im, f"{r}", (x - 12, floor + 20), 0, .4, (0, 0, 0), 1, cv2.LINE_AA)
        for n, name in self.names.items():
            p, _ = self.pose(n)
            along, beside = p[:2] @ [np.cos(out), np.sin(out)], p[:2] @ [-np.sin(out), np.cos(out)]
            if n < 1000 or n >= 2000:
                cv2.putText(im, f"{pretend.kind(name).split()[-1]} {n}" + (f", {abs(beside):.0f} to its {'left' if beside > 0 else 'right'}" if abs(beside) > 25 else ""), (int(size[0] / 2 + (along - middle) * mm) - 30, int(floor - p[2] * mm)), 0, .38, (160, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(im, f"{s:.1f} s, towards {np.degrees(out):.0f} deg", (size[0] - 190, 18), 0, .5, (0, 0, 200), 1, cv2.LINE_AA)
        return im

    def close(self):
        if hasattr(self, "pen"):
            self.pen.close()
        self.context.__exit__(None, None, None)
        self.log.cleanup()


def answer(line, tell=lambda came: None):
    """What has come of a program in a copy of the desk. tell: hears that before the film for the page is drawn, or the brain would have to wait for it."""
    began, worked, came = time.perf_counter(), time.process_time(), None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            twin = Twin(line)
            try:
                since = twin.bus.t
                words, moments = twin.run(line["program"])  # quiet: without the sheet. That is half of what a short program costs
                came = words | dict(sheet="" if line.get("quiet") else base64.b64encode(twin.sheet(since, moments)).decode(), seconds=round(time.perf_counter() - began, 1), worked=round(time.process_time() - worked, 1))
                tell(came)
                if line.get("film"):
                    twin.film(line["film"], since)
            finally:
                twin.close()
    except Exception as no:
        if not came:
            import traceback
            came = dict(error=repr(no)[:300], where=traceback.format_exc()[-900:])
            tell(came)
    return came


if __name__ == "__main__":
    out = sys.stdout
    print("ready", file=out, flush=True)
    for line in sys.stdin:
        answer(json.loads(line), lambda came: print(json.dumps(came), file=out, flush=True))
        gc.collect()  # each desk takes 0.5 GB, and now nobody waits for it
