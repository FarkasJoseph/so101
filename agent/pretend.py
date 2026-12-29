"""The simulated arm at random desks, without the networks and the graphics card that sight.py needs: the outlines are the simulator's own, a mm or two off,
and all the rest is the real code. So one desk takes seconds. practice.py has skills practise at these.
"""
import _thread
import argparse
import builtins
import contextlib
import gc
import io
import json
import re
import shutil
import sys
import tempfile
import threading
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.modules["torch"] = MagicMock(Tensor=type("Tensor", (), {}), __spec__=ModuleSpec("torch", None))  # nothing here needs it, and it takes seconds and 2 GB
import eyes  # noqa: E402
import server  # noqa: E402
sys.modules["transformers"] = MagicMock()
import names  # noqa: E402
import kinematics  # noqa: E402
import tasks  # noqa: E402
from arm import ARM  # noqa: E402
from kinematics import TIP  # noqa: E402
from light import light  # noqa: E402
from table import RGB, Thing, calibrated, side_camera  # noqa: E402

HERE = Path(__file__).parent
kinematics.MODEL = light(kinematics.MODEL)
OFF = 1  # mm: how far off an outline is, each way
LONE = .08  # how often a domino that stands by itself isn't known for one: 2 of 26 on the real arm since it tells that by drawing it (27 December), and 5 of 11 before
SEES, ASKS, PLANS = dict(eye=2.2, wrist=.75), .15, .07  # s of the arm's time: for a new picture, for the words asked of it at once, and for working out the way to a place
SET = 1.5  # and how far off the cameras are set, for one desk
ZEROS = [0, 1.5, 1.6, -2.9, 0]  # deg that its joints are off what it takes for straight. With these the desk slopes in its numbers as in the real arm's, and its level hand is 3 mm lower than it reads
AROUND = json.loads(f.read_text()) if (f := HERE.parent / "calibration" / "around.json").exists() else [[0, 999]]  # see beside()
SLIPPERY = .22  # friction, as smooth plastic has on varnished wood
np.seterr(invalid="ignore")  # places behind a camera
LONGEST = 90  # s of ours for one desk
SAFE = "abs all any bool dict enumerate float int isinstance len list max min range reversed round set sorted str sum tuple zip"  # what a judge can call, and np
tasks.REACH, tasks.SIDE = (150, 330), 40  # mm and deg: where move() can take things, by an arm that was started with --left 42
tasks.TAKEN = [Thing("white box", "white", (250, 200, 42), 402, -160)]  # as in table.AROUND


def kind(name):
    return re.sub(r" \d+$", "", name)


def words(name):
    return {w.rstrip("s") if len(w) > 3 else w for w in name.lower().split()}


class Outlines(names.Names):
    """Names that knows a thing by any of the words in its name."""
    rng = None

    def see(self, im):
        asked, self.known, self.single, self.spoken, self.asked = self.asked, {}, None, {}, ()
        if self.read[0] is not im:
            self.read = im, self.outlines("wrist" if self.eye.bent else "eye"), self.overlooked()
        self.seen, self.missed = self.read[1:]
        self.ask(asked)

    def outlines(self, camera):
        """The simulator's outline of everything in the picture, each a bit off."""
        bus, desk = self.hands.bus, self.hands.bus.m.geom("desk").id
        bus.eye.enable_segmentation_rendering()
        geom = bus.drawn_for(camera)[..., 0].copy()
        glass = np.r_[bus.m.geom_bodyid, 0][bus.drawn_for(camera, bus.glass)[..., 0]]
        bus.eye.disable_segmentation_rendering()
        body = np.r_[bus.m.geom_bodyid, 0][geom]  # -1 is nothing at all
        mm = self.eye.f / self.eye.at[2]  # pixels
        seen = {"desk": (geom == desk) | (geom < 0), "robot arm": ~np.isin(body, [0, *bus.at.values()])}
        for name, i in bus.at.items():
            (x, y), more = OFF * mm * self.rng.normal(size=2), round(abs(grown := OFF * mm * self.rng.uniform(-1, 1)))
            clear = bus.named[name].shape == "cup"
            mask = cv2.morphologyEx(np.uint8((glass if clear else body) == i), cv2.MORPH_CLOSE if clear else cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # the simulator mixes things up at their edges
            mask = (cv2.dilate if grown > 0 else cv2.erode)(mask, np.ones((more + 1, more + 1), np.uint8))
            seen[name] = cv2.warpAffine(mask, np.float32([[1, 0, x], [0, 1, y]]), mask.shape[::-1], flags=cv2.INTER_NEAREST)
        bus.clock.think(SEES[camera])
        return seen

    def overlooked(self):
        """What isn't known by its name in this picture: often a thing that stands on its end, unless others of its kind stand there too."""
        bus = self.hands.bus
        up = [n for n, i in bus.at.items() if abs(bus.d.xmat[i][6]) > .9]
        kinds = [kind(n) for n in up]
        return {n for n in up if kinds.count(kind(n)) == 1 and self.rng.random() < LONE}

    def fits_in(self, asked):
        self.hands.bus.clock.think(ASKS)
        things = self.hands.bus.named
        fits = dict(surface=["desk"], object=things, item=things) | {"desk": ["desk"], "robot arm": ["robot arm"], "piece of paper": [n for n, t in things.items() if t.shape == "pad"]}
        return [[(.9, np.uint8(self.seen[n])) for n in fits.get(name, [n for n in things if words(name) <= words(n) and n not in self.missed]) if self.seen[n].any()] for name in asked]

    def prints(self, outlines):
        return np.zeros((len(outlines), 1))  # here it goes by the names alone


names.Names = Outlines


class Robot(server.Robot):
    """One that needs its time to work out where to go."""

    def reach(self, *where, **how):
        self.bus.clock.think(PLANS)
        return super().reach(*where, **how)


def beside(self, q):
    """Hands.hits(), told what stands around the desk as the real arm's server is: calibration/around.json says how far out it may go which way, [[deg, mm], ...]."""
    x, y, _ = self.kin.fk(q)[0]
    if np.hypot(x, y) > (free := np.interp(way := np.degrees(np.arctan2(y, x)), *np.transpose(AROUND))):
        return f"it would run into what stands around the desk: towards {way:.0f} deg that is free for {free:.0f} mm from the base"
    return type(self).hits(self, q)


def some(kinds, rng, vary):
    """The things for one desk. kinds: [(name, size, how many)]. vary: each kind in other proportions than on the desk before, and a round one now and then."""
    for (name, size, n), color in zip(kinds, rng.permutation([*RGB][:5] * len(kinds))):
        long, wide, high = np.round(size * rng.uniform(.85, 1.3, 3) if vary else size, 1)
        shape = "pad" if size[2] < 3 else "box"
        if vary and shape == "box" and .7 < size[1] / size[2] < 1.4 < size[0] / size[1] and rng.random() < .5:
            shape, wide = "rod", high
        for k in range(n):
            yield Thing(f"{name} {k + 1}" if n > 1 else name, str(color), (long, wide, 1 if shape == "pad" else high), shape=shape)


def lie(bus):
    """Where everything really is."""
    out = {}
    for name, thing in bus.named.items():
        R = bus.d.xmat[bus.at[name]].reshape(3, 3)
        out[name] = dict(shape=thing.shape, size=[float(v) for v in thing.size], at=[round(float(v)) for v in bus.place(name)],
                         rises=[round(float(np.degrees(np.arcsin(min(1, abs(v)))))) for v in R[2]], turn=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))) % 180)
    return out


def judge(code, before, after):
    """What the test that a model has written says of a desk. It has nothing but np in reach."""
    if "__" in code:
        raise ValueError("a judge has no business with __")
    exec(code, world := dict(np=np, __builtins__={name: getattr(builtins, name) for name in SAFE.split()}))
    return bool(world["right"](before, after))


def calibrate(robot, bent, rng):
    """Both cameras and the desk's height, as the real arm has them: from where it thinks its own tip is. It sags under its own weight, the more the further out, and its encoders don't see that."""
    bus, down = robot.bus, np.array([0, 0, 0, 90, -90.])
    m, d, kin, five = bus.m, mujoco.MjData(bus.m), bus.kin, bus.j[:5]
    gives, play = [m.joint(f"{name} gives").qposadr[0] for name in ARM], bus.plays[3] if bus.plays else 0

    def sagging(at, pressed=False):
        """With its tip there, as it thinks: where that and the wrist's camera really are, and how it thinks the gripper is turned. pressed: on the desk, which takes up the play in its joints the other way."""
        q = kin.ik(at, 90, np.r_[-np.degrees(np.arctan2(at[1], at[0])), down[1:]])[0]
        d.qpos[:] = bus.d.qpos
        d.qpos[five], d.qpos[gives] = np.radians(q + bus.true), 0
        for _ in range(3):
            mujoco.mj_forward(m, d)
            d.qpos[gives] = -d.qfrc_bias[gives] / m.jnt_stiffness[gives] - np.sign(d.qfrc_bias[gives]) * (-play if pressed else play)
        kin.fk(q)
        return bus.tip(d), seen_by("wrist", bent), kin.d.xmat[kin.gripper].reshape(3, 3).copy()

    def seen_by(camera, bent=0.):
        """That one, as an Eye that knows where it really is."""
        i = m.camera(camera).id
        turned = Rotation.from_matrix(d.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])).as_rotvec()
        return eyes.Eye([*turned, *d.cam_xpos[i] * 1000 - kin.origin, np.log(360 / np.tan(np.radians(m.cam_fovy[i] / 2))) if abs(bent) < 1e-6 else calibrated()[1][6]], [0, 0, 0], robot.eye.size, bent)
    spots = [(r * np.cos(a), r * np.sin(a)) for r in (150, 200, 250, 300) for a in np.radians((-40, -5, 30))]
    places, really = [], []
    for x, y in spots:  # it touches the desk where it thinks that it is this high
        tip = sagging((x, y, 0))[0]
        places.append((x, y, -sagging((x, y, 0), True)[0][2]))
        really.append((*tip[:2], 0))
    places, really = np.array(places), np.array(really)
    desk = np.linalg.lstsq(np.c_[np.ones(len(places)), np.hypot(*places.T[:2]), places[:, 1]], places[:, 2], rcond=None)[0]

    def believed(eye):
        """A camera that stays where it is, in the arm's own idea of places."""
        pixels = [eye.pixel(p) for p in really]
        return least_squares(lambda c: np.ravel([eyes.Eye(c, desk, eye.size).pixel(p) - at for p, at in zip(places, pixels)]), eye.camera, x_scale=[.1, .1, .1, 100, 100, 100, .1]).x
    eye = seen_by("eye")
    camera = believed(eye)
    looks = [(np.array([x, y, 125]), *sagging((x, y, 125))[1:]) for x, y in spots]
    says = eyes.Eye(camera, desk, eye.size)  # where a place is, the wrist's camera has from the other one
    shown = [(tip, turn, at, says.place(eye.pixel([*wrist.place(at), 0]))) for tip, wrist, turn in looks for at in ((300, 150), (980, 150), (640, 360), (300, 570), (980, 570))]

    def off(c):
        """How far from there (pixels) it thinks to see what the wrist's camera sees."""
        return np.ravel([eyes.carried([*c, wrist.camera[6], bent], tip, turn, desk).pixel([*p, eyes.level(desk, *p)]) - at for tip, turn, at, p in shown])
    wrist, i = looks[0][1], m.camera("wrist").id
    sits = least_squares(off, [*(Rotation.from_quat(m.cam_quat[i], scalar_first=True) * Rotation.from_euler("x", 180, degrees=True)).as_rotvec(), *(m.cam_pos[i] - TIP) * 1000], x_scale=[.1, .1, .1, 10, 10, 10]).x
    camera[3:6] += rng.normal(0, SET, 3)
    robot.eye = eyes.Eye(camera, desk, eye.size)
    robot.sits = [*sits[:3], *sits[3:] + rng.normal(0, SET, 3), wrist.camera[6], bent]
    robot.hands.desk = desk
    if side := calibrated() and side_camera():
        side = believed(eyes.Eye(side, [0, 0, 0], eye.size))
        robot.side_eye = eyes.Eye([*side[:3], *side[3:6] + rng.normal(0, SET, 3), side[6]], desk, eye.size)


@contextlib.contextmanager
def robot_at(things, seed, log, left=42, moves=None):
    """The simulated arm at a desk where these things lie about. things(): what they are. Both of its cameras and its joints are a mm or two off, another way at each desk,
    or a skill would learn to make up for that. moves: a folder with its moves that is for nobody else."""
    rng, real = np.random.default_rng(seed), calibrated()
    Outlines.rng = rng
    tasks.TASKS["practice"] = "", lambda: things(rng), {}, lambda table: False
    with contextlib.redirect_stdout(io.StringIO()):
        robot = Robot(argparse.Namespace(real=False, camera=None, wrist="", left=left, task="practice", seed=seed, view="real" if real else "stand", fast=True, policy=None, program=None, pace=1.5,
                                         names=True, watch=False, ask=False, alone=True, eye=HERE / "sim_eye_stand.json", log=log, port=0))
    m, bus = robot.bus.m, robot.bus
    for g in np.flatnonzero(np.isin(m.geom_bodyid, [*bus.at.values()]) & (m.geom_group != 4) | (np.arange(m.ngeom) == m.geom("desk").id)):
        m.geom_friction[g, 0] = SLIPPERY

    bus.kin.offsets = bus.true + rng.normal(0, SET / 5, 5) + ZEROS
    calibrate(robot, real[1][7] if real else 1e-9, rng)
    if real:
        robot.hands.hits = types.MethodType(beside, robot.hands)
    if real and side_camera():
        robot.side = types.SimpleNamespace(im=None, now=lambda: bus.picture("side").copy())
    robot.hands.bend = 7  # mm: the fingers give way that much, and the real arm knows by how much its own do
    robot.names.met = {kind(name): dict(note="", size=[float(v) for v in thing.size]) for name, thing in bus.named.items()}  # as the real arm knows its things
    robot.names.album.add = lambda name, look: None
    robot.moves = moves or Path(shutil.copytree(server.HERE / "moves", Path(log) / "moves"))
    try:
        yield robot
    finally:
        bus.disconnect()
        gc.collect()  # 300 MB, and Python doesn't see that by itself


def trial(job):
    """One skill at one desk. job: (its source, the call, the judge's source, the kinds of things, vary, the desk's number). Says whether it took it for done, and
    whether it is right."""
    source, call, right, kinds, vary, seed = job
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as log, robot_at(lambda rng: [*some(kinds, rng, vary)], seed, log) as robot:
        bus = robot.bus

        def timed(*what, say=robot.say):
            say(*what)
            robot.said[-1] = f"{bus.clock.t - began:.0f} s: {robot.said[-1]}"
        robot.say, began = timed, bus.clock.t
        before, late = lie(bus), threading.Timer(LONGEST, _thread.interrupt_main)
        late.start()
        try:
            robot.run(f"{source}\ncame = {call}\nprint('It returned', came)")
        except KeyboardInterrupt:
            robot.said.append(f"It was still at it after {LONGEST} s, and was stopped")
        finally:
            late.cancel()
        done = str(getattr(robot, "world", {}).get("came", False)) != "False"
        after = lie(bus)
        return dict(desk=seed, call=call, done=done, right=judge(right, before, after), before=before, after=after, said="\n".join(robot.said)[-2200:], arm=round(bus.clock.t - began))
