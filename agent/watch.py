"""Watches the desk at the camera's own pace while the arm moves, on the processor alone. sight.py finds out what lies where, but that takes the graphics card
and a second or more. This follows what it has outlined, and says when it is worth looking again.

It sees the desk from above, like sight.py's map. The arm is cut out by its joint angles, and what is behind it is covered: that means unknown, not gone.

It knows a thing by its colours, whatever shadow falls on them. The thing has left its place when it looks there like the desk around it now, and it has moved once
it is seen elsewhere too. A hand is what is large, reaches in from outside and hides the grain of the wood. A shadow doesn't hide that, and skin can have the
colour of wood.
"""
import itertools
import threading
from collections import deque

import cv2
import mujoco
import numpy as np

from eyes import CHANGED, REACH, level
from hands import Refused
from kinematics import TIP
from sight import BASE, HIGH, SHAPE

MM, GRID = 2, (SHAPE[0] // 2, SHAPE[1] // 2)  # its map is half as fine as sight.py's: a cell for each 2 mm
SMALL = 320, 180  # it shrinks the pictures to that
LATE = .05, .2  # s: how old a picture can be when it gets here. On the arm's own films it was .1 most of the time
ROUND = 13  # pixels of such a picture that it leaves out around the arm: cables stick out, and high up the camera is off by a cm
SURE = 3  # pictures in which something has to be so
DOUBT = 60  # s for which it says nothing of hands, once SAM 3 has seen none where it did
FAR, HAND = 8, 4500  # mm that a thing has to have gone, and mm2 of a hand that have to be in sight
GRAIN, SAME = 9, .6  # how large a piece of the desk (cells across) shows its grain, and how well that has to fit the last look's (of 1). The bare desk does by .8 and more
WIDE, HARD = 13, .3  # cells across, and how much brighter or darker than what is around: narrower or harder than that is a cable, or the edge of a shadow
JAWS = 0, 60  # mm: they can be anywhere between those
# mm in the gripper's frame: around the wrist's camera and what holds it, which the model of the arm hasn't got, and around what the jaws hold
CAMERA = np.array([(x, y, z) for x in (-28, 16) for y, z in ((15, 25), (15, -15), (66, 34), (97, 18), (97, 8))])
HELD = TIP * 1000 + [15, 0, 0] + 60 * np.array([(np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)) for a in np.arange(0, 6.2, .8) for b in (-1.1, -.4, .4, 1.1)])


def ones(n):
    return np.ones((n, n), np.uint8)


def kinds(look):
    """Which of 64 x 64 colours."""
    c = np.clip(look * .62 + 32, 0, 63).astype(np.int32)
    return c[..., 0] * 64 + c[..., 1]


def near(x):
    """The mean around each cell."""
    return cv2.blur(x, (GRAIN, GRAIN))


def apart(a, b):
    """Where the colours differ."""
    x, y = a[..., 0] - b[..., 0], a[..., 1] - b[..., 1]
    return x * x + y * y > CHANGED ** 2


def unlike(a, b, where):
    """The same without specks, and only there."""
    return cv2.morphologyEx(np.uint8(where & apart(a, b)), cv2.MORPH_OPEN, ones(3)) > 0


class Arm:
    """Where the arm is in the camera's picture, by its joint angles."""

    def __init__(self, kin):
        m, ways = kin.m, np.random.default_rng(0).normal(size=(3, 50))
        self.kin, self.d, self.jaw, self.parts = kin, mujoco.MjData(m), m.joint("gripper").qposadr[0], np.flatnonzero(m.geom_group == 2)
        corners = [HELD / 1000, CAMERA / 1000]
        for g in self.parts:
            mesh = m.mesh(m.geom_dataid[g])
            v = m.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
            corners.append(v[np.unique((v @ ways).argmax(0))])  # those that stick out furthest one way or another
        self.corners, self.of = np.concatenate(corners), np.repeat(np.arange(len(corners)), [len(c) for c in corners])
        self.ends = np.flatnonzero(np.diff(self.of)) + 1

    def shape(self, eye, rows, holds):
        """All that it can hide between those joint angles (deg), however far its jaws are open: 2 in a small picture. 1 where only what it holds can."""
        out, d, spots = np.zeros(SMALL[::-1], np.uint8), self.d, []
        for q, mm in itertools.product(rows, JAWS):
            d.qpos[self.kin.qadr], d.qpos[self.jaw] = np.radians(q + self.kin.offsets), (mm - 14.5) / 73
            mujoco.mj_kinematics(self.kin.m, d)
            at, turn = [np.vstack([body[self.kin.gripper], body[self.kin.gripper], part[self.parts]]) for body, part in ((d.xpos, d.geom_xpos), (d.xmat, d.geom_xmat))]
            spots.append(eye.pixel((np.einsum("nij,nj->ni", turn.reshape(-1, 3, 3)[self.of], self.corners) + at[self.of]) * 1000 - self.kin.origin))
        held, *parts = np.split(np.int32(np.rint(np.stack(spots, 1) * SMALL[0] / eye.size[0])), self.ends)
        for part, what in [(held, int(bool(holds))), *[(part, 2) for part in parts]]:
            cv2.fillConvexPoly(out, cv2.convexHull(part.reshape(-1, 2)), what)
        return out


def middle(cells):
    """mm, from where it is on the map."""
    return cells * MM + MM / 2 - BASE


class Track:
    """One thing that it follows."""

    def __init__(self, outline, colours):
        near = cv2.dilate(np.uint8(outline), ones(21)) > cv2.dilate(np.uint8(outline), ones(3))
        own, around = [cv2.GaussianBlur(np.bincount(kinds(colours[m]), minlength=4096).reshape(64, 64) / max(1, m.sum()), (0, 0), 1).ravel() for m in (outline, near)]
        self.like, self.bare = (own > 2 * around) & (own > .001), (around > 2 * own) & (around > .001)  # which colours are more its own, and which its surroundings'
        self.outline, self.size, self.first = outline, outline.sum(), middle(np.argwhere(outline).mean(0))
        self.at, self.seen = self.first, 0  # where it was last seen (mm), and when. If that is a while ago it is covered now
        self.patch = np.zeros(GRID, bool)  # where else its colours are
        self.whole = 0  # for how many pictures all of it has been in sight, wherever it lies
        self.left, self.signs = 0, 0  # for how many pictures its place has been bare, and in how many it was seen elsewhere since

    def step(self, colours, changed, open, when):
        """Returns the cells that it explains."""
        lay = self.outline & open
        same = lay.any() and changed[lay].mean() < .3
        before, self.whole = self.whole, 0
        if same and not self.hides(open, self.outline):
            self.whole = before + 1
        if same and lay.sum() > .3 * self.size:
            self.at, self.seen, self.left, self.signs = self.first, when, 0, 0
        if self.left < SURE and (same or not lay.any()):  # it lies there, or is covered
            return self.outline
        k = kinds(colours)
        like = cv2.morphologyEx(np.uint8(self.like[k] & open & (changed | self.outline)), cv2.MORPH_CLOSE, ones(3))
        n, labels, stats, middles = cv2.connectedComponentsWithStats(like)
        big = 1 + stats[1:, 4].argmax() if n > 1 else 0
        self.patch = (labels == big) & (big > 0)
        rest = lay & ~self.patch  # it can have moved by less than its own length
        if rest.sum() > .25 * self.size:
            self.left = self.left + 1 if self.bare[k[rest]].mean() > .6 else 0
        if not self.left:  # something covers it
            return np.zeros(GRID, bool)
        if not .4 < self.patch.sum() / self.size < 1.8:  # a hand can have its colours too
            return self.outline
        at = middle(middles[big][::-1])
        if np.linalg.norm(at - self.first) > FAR:
            self.at, self.seen, self.signs, self.whole = at, when, self.signs + 1, 0 if self.hides(open, self.patch) else before + 1
        return self.outline | self.patch

    def hides(self, open, cells):
        """Does the arm hide a part of that, or come near?"""
        return (cv2.dilate(np.uint8(cells), ones(5)) > open).any()


class Watch:
    """The desk as it was at the last look, and what has become of it."""

    def __init__(self, hands, joints):
        """joints(): the arm's newest angles (deg), as somebody else has read them: only one thread can ask the servos."""
        self.hands, self.arm, self.joints, self.past, self.things, self.lock = hands, Arm(hands.kin), joints, deque(maxlen=20), {}, threading.Lock()
        self.eye, self.quiet, self.hand_in = None, 0, deque(maxlen=2 * SURE - 1)  # for how many pictures nothing has moved, and in which of the last ones a hand was in
        self.mistaken, self.doubt = None, -np.inf  # the thing in the jaws, if it is so large that it has passed for a hand. And until when any hand is in doubt

    def __bool__(self):
        """Not before the first look: until then it knows nothing."""
        return self.eye is not None

    def through(self, eye):
        """From now on pictures are from there."""
        x, y = [v * MM + MM / 2 - b for v, b in zip(np.mgrid[:GRID[0], :GRID[1]], BASE)]  # mm
        pixels = eye.pixel(np.c_[x.ravel(), y.ravel(), level(eye.desk, x.ravel(), y.ravel()) + HIGH]).reshape(*GRID, 2)
        self.eye, self.map = eye, np.float32((pixels + .5) * SMALL[0] / eye.size[0] - .5)
        self.view = (pixels > 0).all(2) & (pixels < eye.size).all(2) & (np.hypot(x, y) < REACH) & (x > 0)
        self.was, self.last, self.before = np.zeros((3, *GRID, 3), np.float32)  # as at the last look, in the last picture, and in the last one in which something moved
        self.known, self.changed = np.zeros((2, *GRID), bool)
        self.calm = np.zeros(GRID, np.uint8)  # for how many pictures a cell has looked the same

    def open(self, rows):
        """The cells that the arm doesn't hide, and which of them what it holds doesn't hide either."""
        hides = cv2.remap(cv2.dilate(self.arm.shape(self.eye, rows, self.hands.held), ones(ROUND)), self.map, None, cv2.INTER_NEAREST)
        return self.view & (hides < 2), self.view & (hides < 1)

    def look(self, im, open):
        """The desk from above. Of each cell its colour, in two numbers that don't depend on how bright it is, and its grain: how much brighter it is than those around,
        as a logarithm."""
        top = cv2.remap(cv2.resize(im, SMALL), self.map, None, cv2.INTER_LINEAR)
        bright, a, b = [np.float32(c) for c in cv2.split(cv2.cvtColor(cv2.blur(top, (3, 3)), cv2.COLOR_BGR2LAB))]
        by, seen = 100 / (bright + 30), np.float32(open)
        bright = cv2.log(bright + 1) * seen
        return cv2.merge([(a - 128) * by, (b - 128) * by, bright - near(bright) / (near(seen) + 1e-6) * seen])

    def know(self, im, eye, outlines, hand=False):
        """How the desk is, by a new look, while the arm stands still. outlines: of all that lies there, on sight.py's map. hand: whether that look has seen one."""
        with self.lock:
            if self.hand and not hand:
                self.mistaken = self.hands.held
            if eye is not self.eye:
                self.through(eye)
            open, _ = self.open([np.array(self.joints())])
            self.was[open], self.known, self.when = self.look(im, open)[open], self.known | open, self.hands.clock.perf_counter()
            small = [m[::MM, ::MM] for m in outlines]
            self.things = {i: Track(m, self.was) for i, m in enumerate(small) if (m & open).sum() > .5 * m.sum()}  # not the arm itself

    def follow(self, name, outline):
        """That thing in particular, because the arm is going for it."""
        with self.lock:
            self.things[name] = Track(outline[::MM, ::MM], self.was)

    def step(self, im):
        """One picture, that has come in just now."""
        self.when = self.hands.clock.perf_counter()
        self.past.append((self.when, *self.joints()))
        t, *joints = np.array(self.past).T
        with self.lock:
            open, clear = self.open([np.array([np.interp(self.when - late, t, joint) for joint in joints]) for late in LATE])
            now = self.look(im, open)
            same = open & ~apart(now, self.last) & (abs(now[..., 2] - self.last[..., 2]) < .05)
            self.calm = np.where(same, np.minimum(self.calm, 99) + 1, 0).astype(np.uint8)
            calm = cv2.erode(self.calm, ones(GRAIN))  # a moving cable has to be gone from all around
            new = ~self.known & (calm > 5)  # what the arm hid until now
            self.was[new], self.known, self.last = now[new], self.known | new, now
            self.changed = unlike(now, self.was, open & self.known)
            self.quiet += 1
            if unlike(now, self.before, open).sum() > 30:
                self.before, self.quiet = now, 0
            mine, theirs = np.zeros((2, *GRID), np.uint8)
            for thing in self.things.values():
                mine |= thing.step(now, self.changed, open, self.when)
                theirs |= thing.patch
            free = clear & self.known & (cv2.dilate(mine, ones(5)) == 0)
            grain, plain = self.grain(now[..., 2], np.float32(open & self.known))
            hard = cv2.dilate(np.uint8(np.maximum(abs(now[..., 2]), abs(self.was[..., 2])) > HARD), ones(7)) > 0
            self.strange = self.large(free & np.where(plain, self.changed, ~grain) & ~hard, clear)
            had = self.hand
            self.hand_in.append(self.strange.any())
            if self.hand != had:  # it has just come or gone, and that needn't show in the colours
                self.quiet = 0
            fits = grain & ~self.changed
            cv2.accumulateWeighted(now, self.was, .1, np.uint8(free & fits))  # the light changes slowly
            new = free & ~fits & (calm > 25) & ~self.strange & (theirs == 0)  # and cables come to lie elsewhere
            self.was[new] = now[new]

    def grain(self, now, seen):
        """Where the desk shows the same grain as at the last look: a shadow doesn't hide it, but a hand does, whatever its colour. And where it had none."""
        now, was = now * seen, self.was[..., 2] * seen
        rough = near(was * was)
        return near(now * was) > SAME * cv2.sqrt(near(now * now) * rough), rough < 1e-4

    def large(self, odd, clear):
        """The patches of that which are as large as a hand and reach in from where it can't see."""
        most = np.uint8(cv2.blur(np.float32(odd), (7, 7)) > .5)
        _, patches, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(most, cv2.MORPH_OPEN, ones(WIDE)))
        rim = clear & (cv2.erode(np.uint8(clear), ones(WIDE), borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0)
        return np.isin(patches, [i for i in np.flatnonzero(stats[:, 4] * MM * MM > HAND) if i and (patches[rim] == i).any()])

    @property
    def hand(self):
        """Is there one in the arm's reach?"""
        return sum(self.hand_in) >= SURE and self.when > self.doubt and not (self.mistaken and self.mistaken is self.hands.held)

    def wrong(self):
        """That was no hand: the arm has moved something itself, the sun is on the desk, or the pictures come in late because the PC is busy."""
        with self.lock:
            self.was[self.strange] = self.last[self.strange]
        self.doubt = self.when + DOUBT

    def awake(self):
        if self.hands.clock.perf_counter() - self.when > 1:
            raise Refused("it gets no pictures of the desk any more")

    def busy(self):
        """Is somebody at work on the desk? What looks like a hand but hasn't moved for a second is for sight.py to judge."""
        self.awake()
        return self.quiet < (30 if self.hand else 6)

    def thing(self, name):
        """What it follows under that name. A place can be a pixel too, and there is nothing to follow there."""
        return self.things.get(name) if isinstance(name, str) else None

    def upset(self, name):
        """What speaks against going on to that thing, if anything does."""
        self.awake()
        if self.hand:
            return "there is a hand in the arm's reach"
        thing = self.thing(name)
        if thing and thing.left >= SURE:
            return f"the {name} " + ("has moved" if thing.signs >= SURE else "isn't where it lay")

    def sees(self, name):
        """Is all of that thing in sight now, wherever it lies?"""
        thing = self.thing(name)
        return thing is not None and thing.whole >= SURE

    def untouched(self, name=None):
        """Does that thing lie as at the last look, and all else that is in sight, with no hand near it?"""
        return not self.hand and (not name or self.sees(name) and not self.thing(name).left) and not cv2.morphologyEx(np.uint8(self.changed), cv2.MORPH_OPEN, ones(5)).any()  # cables are thinner

    def run(self, camera):
        """For a thread of its own: every third picture of that webcam, as soon as it is there. All of them kept half a core busy, and Python lets the arm's own thread run only when this one doesn't."""
        cv2.setNumThreads(1)  # with all of them it is hardly quicker, and takes twice the processor's time
        n = 0
        while True:
            with camera.fresh:
                camera.fresh.wait_for(lambda: camera.n > n + 2)
                im, n = camera.im, camera.n
            if self.eye:
                self.step(im)
