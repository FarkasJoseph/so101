"""The simulated arm at random desks, without the networks and the graphics card that sight.py needs: the outlines are the simulator's own, a mm or two off,
and all the rest is the real code. So one desk takes seconds. practice.py has skills practise at these.
"""
import _thread
import argparse
import builtins
import contextlib
import gc
import io
import re
import shutil
import sys
import tempfile
import threading
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.modules["torch"] = MagicMock(Tensor=type("Tensor", (), {}), __spec__=ModuleSpec("torch", None))  # nothing here needs it, and it takes seconds and 2 GB
import eyes  # noqa: E402
import server  # noqa: E402
sys.modules["transformers"] = MagicMock()
import names  # noqa: E402
import tasks  # noqa: E402
from kinematics import TIP  # noqa: E402
from table import RGB, Thing, calibrated  # noqa: E402

HERE = Path(__file__).parent
OFF = 1  # mm: how far off an outline is, each way
SET = 1.5  # and how far off the cameras are set, for one desk
SLIPPERY = .22  # friction, as smooth plastic has on varnished wood
np.seterr(invalid="ignore")  # places behind a camera
LONGEST = 90  # s of ours for one desk
SAFE = "abs all any bool dict enumerate float int isinstance len list max min range reversed round set sorted str sum tuple zip"  # what a judge can call, and np
tasks.REACH, tasks.SIDE = (150, 330), 40  # mm and deg: where move() can take things, by an arm that was started with --left 42


def words(name):
    return {w.rstrip("s") if len(w) > 3 else w for w in name.lower().split()}


class Outlines(names.Names):
    """Names that knows a thing by any of the words in its name."""
    rng = None

    def see(self, im):
        """The simulator's outline of everything in the picture, each a bit off."""
        bus, asked, self.known, self.single, self.spoken, self.asked = self.hands.bus, self.asked, {}, None, {}, ()
        bus.eye.enable_segmentation_rendering()
        camera = "wrist" if self.eye.bent else "eye"
        geom = bus.drawn_for(camera)[..., 0].copy()
        glass = np.r_[bus.m.geom_bodyid, 0][bus.drawn_for(camera, bus.glass)[..., 0]]
        bus.eye.disable_segmentation_rendering()
        body = np.r_[bus.m.geom_bodyid, 0][geom]  # -1 is nothing at all
        mm = self.eye.f / self.eye.at[2]  # pixels
        self.seen = {"desk": body == 0, "robot arm": ~np.isin(body, [0, *bus.at.values()])}
        for name, i in bus.at.items():
            (x, y), more = OFF * mm * self.rng.normal(size=2), round(abs(grown := OFF * mm * self.rng.uniform(-1, 1)))
            clear = bus.named[name].shape == "cup"
            mask = cv2.morphologyEx(np.uint8((glass if clear else body) == i), cv2.MORPH_CLOSE if clear else cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # the simulator mixes things up at their edges
            mask = (cv2.dilate if grown > 0 else cv2.erode)(mask, np.ones((more + 1, more + 1), np.uint8))
            self.seen[name] = cv2.warpAffine(mask, np.float32([[1, 0, x], [0, 1, y]]), mask.shape[::-1], flags=cv2.INTER_NEAREST)
        self.ask(asked)

    def fits_in(self, asked):
        things = self.hands.bus.named
        fits = dict(surface=["desk"], object=things, item=things) | {"desk": ["desk"], "robot arm": ["robot arm"], "piece of paper": [n for n, t in things.items() if t.shape == "pad"]}
        return [[(.9, np.uint8(self.seen[n])) for n in fits.get(name, [n for n in things if words(name) <= words(n)]) if self.seen[n].any()] for name in asked]

    def prints(self, outlines):
        return np.zeros((len(outlines), 1))  # here it goes by the names alone


names.Names = Outlines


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


def trial(job):
    """One skill at one desk. job: (its source, the call, the judge's source, the kinds of things, vary, the desk's number). Says whether it took it for done, and
    whether it is right."""
    source, call, right, kinds, vary, seed = job
    rng, real = np.random.default_rng(seed), calibrated()
    Outlines.rng = rng
    tasks.TASKS["practice"] = "", lambda: [*some(kinds, rng, vary)], {}, lambda table: False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as log:
        with contextlib.redirect_stdout(io.StringIO()):
            robot = server.Robot(argparse.Namespace(real=False, camera=None, wrist="", left=42, task="practice", seed=seed, view="real" if real else "stand", fast=True, policy=None, program=None, pace=1.5,
                                                    names=True, watch=False, ask=False, eye=HERE / "sim_eye_stand.json", log=log, port=0))
        m, bus = robot.bus.m, robot.bus
        for g in np.flatnonzero(np.isin(m.geom_bodyid, [*bus.at.values()]) | (np.arange(m.ngeom) == m.geom("desk").id)):
            m.geom_friction[g, 0] = SLIPPERY
        # the arm and both cameras are a mm or two off, another way at each desk, or a skill would learn to make up for that
        def camera(name, turned, at):
            fov = m.cam_fovy[m.camera(name).id]
            return [*Rotation.from_matrix(turned @ np.diag([1, -1, -1])).as_rotvec(), *at + rng.normal(0, SET, 3), np.log(360 / np.tan(np.radians(fov / 2)))]
        eye, wrist = m.camera("eye").id, m.camera("wrist").id
        robot.eye = eyes.Eye(camera("eye", bus.d.cam_xmat[eye].reshape(3, 3), bus.d.cam_xpos[eye] * 1000 - bus.kin.origin), robot.eye.desk, robot.eye.size)
        sits = camera("wrist", Rotation.from_quat(m.cam_quat[wrist], scalar_first=True).as_matrix(), (m.cam_pos[wrist] - TIP) * 1000)
        robot.sits = [*sits[:6], *(real[1][6:] if real else (sits[6], 1e-9))]  # how long its lens is, and how bent
        robot.hands.bend = 5  # mm: the fingers give way that much, and the real arm knows by how much its own do
        bus.kin.offsets = bus.true + rng.normal(0, SET / 5, 5)
        robot.names.met = {re.sub(r" \d+$", "", name): dict(note="", size=[float(v) for v in thing.size]) for name, thing in bus.named.items()}  # as the real arm knows its things
        robot.names.album.add = lambda name, look: None
        robot.moves = Path(shutil.copytree(server.HERE / "moves", Path(log) / "moves"))  # what is kept in here is for nobody else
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
        out = dict(desk=seed, call=call, done=done, right=judge(right, before, after), before=before, after=after, said="\n".join(robot.said)[-2200:], arm=round(bus.clock.t - began))
        bus.disconnect()
    del robot, bus, m
    gc.collect()  # 300 MB, and Python doesn't see that by itself
    return out
