"""The whole harness without an arm: a simulated desk with the same three cameras, behind the same server. To try it out, and to try a change before the real arm gets it.

    uv run --project vla agent/simulated.py loose --seed 26
    uv run --project vla agent/brain.py "Stand all the dominoes up in a row."          in another terminal
    uv run agent/live.py                                                               and to watch it, with --page on the first one: http://localhost:8020

It moves as fast as the real arm and needs no graphics card, only 2 GB of memory, and 0.5 GB for each copy that the brain dreams in. What the recogniser would find in a picture the simulator says.
The lines that begin with TRUTH are how things really are now, whatever the brain believes.
"""
import argparse
import json
import queue
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import pretend  # first: it has a stand-in for torch
import names
import plain
import server
import table
import tell
from table import Thing

HERE = Path(__file__).parent
CUP, WIDE, HIGH = "clear plastic cup", 91, 77  # mm
SMALL = [Thing(f"domino {k + 1}", "white", (48, 25.5, 8.5)) for k in range(5)] + [Thing("eraser", "pink", (60, 21, 14))]
STRANGE = [Thing("marker", "green", (130, 13, 13), shape="rod"), Thing("glue stick", "yellow", (84, 27, 27), parts=(("round", 27, 27, 62), ("round", 25, 25, 22))), Thing("battery", "black", (50, 14, 14), shape="rod"),
           Thing("red cube", "red", (30, 30, 30)), Thing("blue cube", "blue", (22, 22, 22)), Thing("matchbox", "orange", (54, 36, 15))]
DESKS = dict(loose="five dominoes and an eraser lie about, and an empty cup stands aside", full="all of that is in the cup, the eraser on top", tipped="the cup has fallen over, and what was in it lies about",
             upside="the cup stands upside down", strange="things that it has never handled, and the cup")
PIPS = (1, 5), (2, 3), (4, 6), (1, 3), (5, 6)
DOTS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (1, 1), (-1, 1), (1, -1)], 5: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)],
        6: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, -1), (0, 1)]}
INK = {1: (.1, .35, .8), 2: (.1, .4, .2), 3: (.8, .2, .35), 4: (.3, .3, .25), 5: (.15, .2, .6), 6: (.8, .6, .1)}


def turned(deg):
    return Rotation.from_euler("z", deg, degrees=True)


def apart(rng, things, ahead, across, clear):
    """A place on the desk for each of these, none of them near another. clear: [(x, y, how much room that needs)]"""
    while True:
        taken, out = [*clear], {}
        for t in things:
            half = t.size[0] / 2
            for _ in range(400):
                p = rng.uniform((ahead[0], across[0]), (ahead[1], across[1]))
                if 165 < np.hypot(*p) < 320 and all(np.hypot(*(p - q[:2])) > q[2] + half + 14 for q in taken):
                    break
            else:
                break
            taken.append((*p, half))
            out[t.name] = [*p, t.size[2] / 2 + 1], turned(rng.uniform(0, 180))
        else:
            return out


def lay(desk, rng):
    """Where everything is on that desk: {its name: (where its middle is, in mm from the arm's base, how it is turned)}. What isn't in there stays out of sight."""
    aside = {CUP: ([120, -190, HIGH / 2 + .5], turned(0))}
    if desk == "loose":
        return aside | apart(rng, SMALL, (165, 320), (-110, 190), [(120, -190, 60)])
    if desk == "strange":
        return aside | apart(rng, STRANGE, (150, 310), (-110, 190), [(120, -190, 60)])
    if desk == "full":
        inside = {t.name: ([88 + rng.uniform(-6, 6), 235 + rng.uniform(-6, 6), 12 + 13 * k], turned(rng.uniform(0, 180))) for k, t in enumerate(SMALL)}
        return {CUP: ([88, 235, HIGH / 2 + .5], turned(0))} | inside
    if desk == "upside":
        far = {t.name: ([30 + rng.uniform(-14, 14), -255 - 13 * k, 6], turned(rng.uniform(0, 180))) for k, t in enumerate(SMALL)}
        return {CUP: ([rng.uniform(205, 260), rng.uniform(-40, 90), HIGH / 2 + .5], Rotation.from_quat([1, 0, 0, 0]))} | far
    out, way = rng.uniform(215, 290), np.radians(rng.uniform(-10, 45))  # tipped
    points, lean = way + rng.uniform(-np.pi, np.pi), np.arctan2(.19 * WIDE, HIGH)  # its foot is narrower, so its middle line slopes
    up, side = np.array([np.cos(points) * np.cos(lean), np.sin(points) * np.cos(lean), np.sin(lean)]), np.array([-np.sin(points), np.cos(points), 0])
    at = out * np.cos(way), out * np.sin(way)
    return {CUP: ([*at, .405 * WIDE * np.cos(lean) + 1], Rotation.from_matrix(np.c_[np.cross(side, up), side, up]))} | apart(rng, SMALL, (150, 320), (-120, 200), [(*at, 60)])


def dress(spec):
    """Looks only: wood on the desk, tape on the finger that doesn't move, and dots on the dominoes, for Opus tells things by those."""
    rng, n, box = np.random.default_rng(5), 1024, mujoco.mjtGeom.mjGEOM_BOX
    grain = lambda w, h: cv2.resize(rng.random((max(2, n // h), max(2, n // w))).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) - .5
    im = np.uint8(255 * np.clip(np.array([.47, .30, .20]) * (1 + .42 * (grain(70, 1) + .7 * grain(150, 3) + .5 * grain(400, 50))[..., None]), 0, 1))
    spec.add_texture(name="wood", type=mujoco.mjtTexture.mjTEXTURE_2D, width=n, height=n, nchannel=3).data = im.tobytes()
    wood = spec.add_material(name="wood", specular=.15, texrepeat=[2.2, 2.2], texuniform=True)
    wood.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood"
    spec.geom("desk").rgba, spec.geom("desk").material = [1, 1, 1, 1], "wood"
    for pos, size, tilt in (([-.0155, -.001, -.090], [.0058, .0085, .0165], -.12), ([-.0195, -.001, -.079], [.0085, .0095, .014], -.2)):
        spec.body("gripper").add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=pos, size=size, euler=[0, tilt, 0], rgba=[.24, .15, .13, 1], mass=0, contype=0, conaffinity=0, group=2)
    only_seen = dict(mass=0, contype=0, conaffinity=0, group=0)
    for k, (t, ends) in enumerate(zip(SMALL, PIPS)):
        (long, wide, high), up = np.array(t.size) / 1000, -1 if k % 2 else 1  # every other one lies on its face
        spec.body(t.name).add_geom(type=box, pos=[0, 0, up * high / 2], size=[.0006, wide * .38, .0002], rgba=[.1, .1, .1, 1], **only_seen)
        for end, pips in zip((-1, 1), ends):
            for i, j in DOTS[pips]:
                spec.body(t.name).add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[end * long / 4 + i * long * .13, j * wide * .25, up * high / 2], size=[.0026, .0002, 0], rgba=[*INK[pips], 1], **only_seen)


def recognised(self, im, eye):
    """What names.py finds on the real desk with its networks: here by the simulator's own outlines. The clear cup it finds by its rim, as there."""
    out = []
    for name in {pretend.kind(n) for n in self.hands.bus.at}:
        if not (found := self.round(im, eye, name)):
            continue
        with self.other(im, eye, name):
            lines = [(self.footprint(o["line"], min(self.size(name) or [8]))[0], o["line"]) for o in self.every(name)]
        for o in found:
            if name == CUP:
                if eye.bent:
                    continue
                at = self.ring(o["x"], o["y"]) or (o["x"], o["y"])
                o |= dict(x=at[0], y=at[1], long=WIDE - 1, wide=WIDE - 1, high=HIGH - 5, open=True)
            elif not (o["whole"] or o["long"] > 25):
                continue
            line = min(lines, key=lambda line: np.hypot(line[0][0] - o["x"], line[0][1] - o["y"]))[1][::2].tolist()
            out.append(o | dict(outline=line, name=name, sure=.9, size=self.size(name), whole=o["whole"] or not eye.bent and np.hypot(o["x"], o["y"]) < 330))
    return out


class Shown:
    """The robot as live.py's page wants it: with webcams."""
    page = SimpleNamespace(view=SimpleNamespace(url=""), offer=None, aimed=(None, ()), shapes=[], press=lambda what: None)

    def __init__(self, simulated):
        self.simulated = simulated

    def __getattr__(self, name):
        cams = [SimpleNamespace(at=self.simulated.when, im=im) for im in self.simulated.shots]
        return cams[:2] if name == "webcams" else cams[2] if name == "side" else getattr(self.simulated.robot, name)


class Desk:
    """That robot at that desk, on the wall's clock. Everything runs on one thread, because the renderer belongs to the one that has made it."""

    def __init__(self, robot, desk, seed, often=np.inf):
        """often: s between two pictures of each camera, also if nobody asks for any."""
        self.robot, self.bus, self.jobs, self.asked, self.past, self.often = robot, robot.bus, queue.Queue(), [], [], often
        self.shots, self.when, m, d = [None] * 3, 0, robot.bus.m, robot.bus.d
        self.camera = lambda name: self.bus.picture(name).copy()
        robot.hands.kin.lo[[0, 4]], robot.hands.kin.hi[[0, 4]] = (-110, -135), (65, 50)  # as far as the real one's base and wrist may turn
        robot.desk.went.extend([12.] * 3)  # what an arm knows about itself that has stood things up before, see record.py. The real one keeps that in calibration/eye.json
        self.empty()
        awake, m.opt.enableflags = m.opt.enableflags, m.opt.enableflags & ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        for name, (at, how) in lay(desk, np.random.default_rng(seed + 7)).items():
            q = m.jnt_qposadr[m.body_jntadr[self.bus.at[name]]]
            d.qpos[q:q + 3], d.qpos[q + 3:q + 7] = (np.array(at) + self.bus.kin.origin) / 1000, how.as_quat(scalar_first=True)
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        self.bus.clock.sleep(1.5)
        m.opt.enableflags = awake
        known, robot.names = robot.names, robot.names
        known.wake, known.album.of, known.lie, known.im = lambda *a: None, {}, [], None
        known.ring = lambda x, y: robot.ring(x, y)
        known.met[CUP]["size"] = [WIDE, WIDE, HIGH]
        robot.shots, robot.taken = lambda: [*self.shots], lambda: self.when
        for name in ("glance", "sights"):
            setattr(robot, name, self.after_a_picture(getattr(robot, name)))
        replay, robot.replay = robot.replay, lambda: self.replayed(replay)
        self.bus.watch = self.watch
        sleep, began, wall = self.bus.clock.sleep, self.bus.clock.t, time.time()

        def paced(dt):
            sleep(dt)
            time.sleep(max(0, self.bus.clock.t - began - (time.time() - wall)))
        self.bus.clock.sleep = paced

    def empty(self):
        """Its cameras have seen this desk with nothing on it, like the real ones."""
        r, m = self.robot, self.bus.m
        ours, groups = np.isin(m.geom_bodyid, [*self.bus.at.values()]), m.geom_group.copy()
        m.geom_group[ours] = 5  # not drawn
        r.plain, r.plain_side = plain.Plain(), plain.Plain()
        for scene, name in ((r.plain, "eye"), (r.plain_side, "side")):
            scene.im = self.camera(name).astype(np.float32)
            scene.n = np.full(scene.im.shape[:2], 8, np.int32)
        m.geom_group[:] = groups
        r.scenes = lambda: [(r.eye, r.plain, lambda: self.camera("eye")), (r.side_eye, r.plain_side, lambda: self.camera("side"))]
        r.pictures = lambda many=5: [*zip(*[[now() for *_, now in r.scenes()]])]
        r.scenery = r.steady = lambda: None

    def watch(self, _):
        """After each step of the physics: what the replay needs, and pictures for whoever waits for some."""
        if not self.past or self.bus.clock.t - self.past[-1][0] > .05:
            self.past = self.past[-6000:] + [(self.bus.clock.t, self.bus.d.qpos.copy(), time.monotonic())]
        if self.asked or time.monotonic() - self.when > self.often:
            waiting, self.asked[:] = [*self.asked], []
            self.shots, self.when = [self.camera(name) for name in ("eye", "wrist", "side")], time.monotonic()
            for one in waiting:
                one.set()

    def after_a_picture(self, what):
        def then(*args):
            self.asked.append(waits := threading.Event())
            waits.wait(20)
            return what(*args)
        return then

    def replayed(self, replay):
        """The last move from its films, which are drawn only now. The simulator can run behind the wall's clock for a while, so it goes by the simulator's."""
        r, (began, ended) = self.robot, self.robot.played
        simulated = lambda t: float(np.interp(t, [p[2] for p in self.past], [p[0] for p in self.past]))
        last = {what: t for t, what in r.hands.moments}
        wanted = [(t + s, simulated(t) + s) for t in last.values() for s in server.REPLAY if simulated(t) + s <= simulated(ended) + .05] or [(t, simulated(t)) for t in np.linspace(began, ended, 6)]
        r.reel, reel = self.submit(self.drawn, wanted).result(), r.reel
        r.played = began - 10, ended + 10
        try:
            return replay()
        finally:
            r.reel, r.played = reel, (began, ended)

    def drawn(self, wanted):
        m, out = self.bus.m, []
        small, past = mujoco.Renderer(m, 432, 768), mujoco.MjData(m)
        for t, then in wanted:
            past.qpos[:] = min(self.past, key=lambda p: abs(p[0] - then))[1]
            mujoco.mj_forward(m, past)
            ims = []
            for name in ("eye", "wrist", "side"):
                small.update_scene(past, name, self.bus.glass)
                ims.append(cv2.imencode(".jpg", small.render()[..., ::-1])[1])
            out.append((t, ims))
        small.close()
        return out

    def truth(self):
        """What a judge would want to know."""
        d, z, cup = self.bus.d, lambda n: self.bus.d.xmat[self.bus.at[n]].reshape(3, 3)[2], self.bus.at[CUP]
        rest = [n for n in self.bus.at if n != CUP and np.hypot(*self.bus.place(n)[:2]) < 450]
        low = lambda n: d.xpos[self.bus.at[n]][2] * 1000 - self.bus.kin.origin[2]
        return {"standing on end": [n for n in rest if abs(z(n)[0]) > .95 and low(n) < 32], "in or under the cup": [n for n in rest if np.hypot(*(d.xpos[self.bus.at[n]] - d.xpos[cup])[:2]) < .042],
                "the cup": "stands" if z(CUP)[2] > .95 else "stands upside down" if z(CUP)[2] < -.95 else "lies or is on its way"}

    def tell(self):
        was = None
        while True:
            time.sleep(1)
            if (now := self.truth()) != was:
                print(f"TRUTH {self.bus.clock.t:.0f} s", json.dumps(was := now), flush=True)

    def submit(self, job, *args):
        """As server.serve() wants it from its pool, but that is this thread here."""
        self.jobs.put((done := Future(), job, args))
        return done

    def work(self):
        while True:
            try:
                done, job, args = self.jobs.get(timeout=.05)
            except queue.Empty:
                self.bus.clock.sleep(.05)
                continue
            try:
                done.set_result(job(*args))
            except BaseException as no:
                done.set_exception(no)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="; ".join(f"{k}: {v}" for k, v in DESKS.items()))
    ap.add_argument("desk", nargs="?", choices=DESKS, default="loose")
    ap.add_argument("--seed", type=int, default=0, help="another number puts the things elsewhere")
    ap.add_argument("--port", type=int, default=server.PORT)
    ap.add_argument("--pace", type=float, default=1.5, help="how fast the arm moves")
    ap.add_argument("--page", action="store_true", help="draw the cameras' pictures twice a second, for live.py's page")
    ap.add_argument("--notebook", type=Path, help="what the brain has written down for itself before (default: nothing yet). Its new notes don't go in there")
    args = ap.parse_args()
    furnish = table.Table.furnish

    def furnished(self, spec):
        furnish(self, spec)
        dress(spec)
    table.Table.furnish = furnished
    names.Names.all_round = recognised
    things = [Thing(CUP, "white", (WIDE, WIDE, HIGH), -250, 260, shape="cup")] + [Thing(t.name, t.color, t.size, -250 - 60 * (i // 6), 60 * (i % 6) - 150, shape=t.shape, parts=t.parts)
                                                                                 for i, t in enumerate(SMALL + STRANGE * (args.desk == "strange"))]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as log, pretend.robot_at(lambda rng: things, args.seed, log, left=110) as robot:
        desk = Desk(robot, args.desk, args.seed, .5 if args.page else np.inf)
        robot.args.port, robot.hands.pace = args.port, args.pace
        if args.page:
            tell.tell(Shown(desk), threading.get_ident())
        if args.notebook:
            shutil.copy(args.notebook, robot.things.with_name("notebook.txt"))
        threading.Thread(target=desk.tell, daemon=True).start()
        threading.Thread(target=server.serve, args=(robot, desk), daemon=True).start()
        print(f"A desk where {DESKS[args.desk]}. For the brain: --port {args.port}. Ctrl+C ends this. What the brain writes down is in {robot.things.with_name('notebook.txt')} until then", flush=True)
        desk.work()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
