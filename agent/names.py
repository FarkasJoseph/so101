"""Works out how to take things and where they fit, from what sight.py sees: geometry with their outlines, and nothing about any thing in particular.
Nothing in here moves the arm: server.py does, with take() and put().
"""
from collections import namedtuple

import cv2
import numpy as np

from eyes import REACH
from hands import FINGER, NEAR, UP, WIDEST, Refused, along, turned
from sight import BASE, FLAT, SHAPE, Sight, cell, grow

ROOM, TIP, BESIDE, GAP = 4, 14, 24, 8  # mm: what an outline can be off, how wide a fingertip is, what it needs beside a thing, and what stays free around one
PALM = 40  # mm: how much of a tall thing fits between the fingers
STANDS, LEAN = 50, 40  # mm: from this height on it takes things with the gripper leaning that far (deg), if it can. That forgives more
STRAIGHT, FURTHER = 330, 50  # mm: so far out it can point down. Beyond that it leans that far (deg)
BODY, OVER = 45, 25  # mm: how far around its tip the arm is thicker than a finger, and how far over things it passes
WAYS = {"in front of": 0, "left of": 90, "behind": 180, "right of": -90}  # deg, as the arm sees it: in front of a thing is further away from it
FAR = 125  # mm from middle to middle: far left of it, and not just left
TURNS, TURNING = range(-150, 181, 30), 4  # deg: how it may turn a thing to make it fit, and how many of them are as bad as being a mm further off

# what, where it was taken, their direction, its width there, how far up, from which pose, what was bare then, how far the gripper leant, its name, and the grip
# as learn() keeps it
Took = namedtuple("Took", "thing at jaws wide up over bare lean name grip")


def moved(mask, turn, at, to):
    """The map with what was `at` (mm) moved `to`, and everything turned around it."""
    (x, y), (u, v), c, s = at + BASE, to + BASE, *along(turn)
    return cv2.warpAffine(np.uint8(mask), np.float32([[c, s, v - c * y - s * x], [-s, c, u + s * y - c * x]]), SHAPE[::-1], flags=cv2.INTER_NEAREST) > 0


def lies(x, y, where, there, give=0):
    """How far (mm) a thing with its middle at (x, y) is from that other one, if it lies `where` from it. Otherwise inf. give: how many deg and mm it may
    be off."""
    u, v = np.subtract(x, there.at[0]), np.subtract(y, there.at[1])
    far, way = np.hypot(u, v), where.removeprefix("far ")
    if way == "on":
        hull = cv2.convexHull(np.argwhere(there.foot)[:, ::-1])  # a thing on it may hide its middle
        so = cv2.fillConvexPoly(np.zeros(SHAPE, np.uint8), hull, 1)[cell(x, y)] > 0
    elif way == "at":
        so = far < 15 + give
    elif way == "next to":
        so = far < 60 + 2 * np.sqrt(there.foot.sum())
    elif way in WAYS:
        so = np.abs(turned(np.degrees(np.arctan2(v, u)) - WAYS[way])) < 30 + give
    else:
        raise Refused(f"it doesn't know {where!r}, only on, next to, {', '.join(WAYS)}, far left of and so on, and at a pixel")
    return np.where(so & (far > (FAR - give) * (way != where)), far, np.inf)


class Names(Sight):
    def __init__(self, hands, sim=None):
        super().__init__(sim)
        self.hands, self.took = hands, None
        hands.home = np.r_[0, UP, 0]  # there it hides nothing on the desk from the camera
        self.was = {}  # where things were that others were put on

    def look(self, im, eye):
        self.held = self.hands.tip() if self.hands.held else None
        if super().look(im, eye):
            self.around()

    def around(self, *but):
        """Has the arm mind everything tall except those things."""
        self.top = cv2.dilate(self.tops(*but), np.ones((2 * BODY + 1, 2 * BODY + 1), np.uint8))
        self.low = cv2.dilate(self.top, np.ones((31, 31), np.uint8)) == 0  # where it can come down, with some room to leave again
        self.hands.clear = lambda x, y, z: self.top[cell(x, y)] < max(z - OVER, 1)

    def can(self, x, y, jaws):
        """Can the gripper come down there, with its jaws along that direction (deg), or leaning? Give or take 5 deg: Hands.down() knows for sure."""
        lo, hi, way = self.hands.kin.lo, self.hands.kin.hi, np.degrees(np.arctan2(y, x))
        wrist = -90 if jaws is None else turned(jaws - way + 4.5)
        far, most = np.hypot(x, y), REACH if jaws is None else STRAIGHT
        return self.low[cell(x, y)] & (lo[4] + 3 < wrist) & (wrist < hi[4] - 3) & (lo[0] < -way) & (-way < hi[0]) & (110 < far) & (far < most)

    def grips(self, thing, bare):
        """[(how bad, where, direction of the jaws, width)] of the places where both fingers have room. Good is near its middle, narrow, and with sides
        that are parallel there."""
        to, out = np.array([150, 0]), []
        for jaws in range(0, 180, 10):
            flat, room = [moved(m, -jaws, thing.at, to) for m in (thing.foot, bare & ~thing.foot)]  # now the jaws close along x
            thick, room = cv2.dilate(np.uint8(flat), np.ones((1, TIP))), cv2.erode(np.uint8(room), np.ones((1, TIP)))
            for col in range(BASE[1] - 100, BASE[1] + 101, 3):
                for a, b in np.flatnonzero(np.diff(np.r_[0, thick[:, col], 0])).reshape(-1, 2):
                    if not 4 < b - a < WIDEST - 2 * ROOM or a < BESIDE or not (room[a - BESIDE:a - 1, col].all() and room[b + 1:b + BESIDE, col].all()):
                        continue
                    ends = [s[[0, -1]] + a for c in (col - TIP // 2 + 1, col, col + TIP // 2 - 1) if len(s := np.flatnonzero(flat[a:b, c]))]
                    off = np.array([(a + b - 1) / 2, col]) - BASE - to
                    where = thing.at + off[0] * along(jaws) + off[1] * along(jaws + 90)
                    if len(ends) == 3 and any(self.can(*where, j) for j in (jaws, jaws + 180, None)):
                        out.append((np.hypot(*off) + (b - a) / 2 + 2 * np.ptp(ends, axis=0).sum(), where, jaws, b - a))
        return out

    def on(self, thing, where, jaws):
        """A grip as the thing has it, however that lies: how far along and across it from its middle (mm), the jaws' direction (deg), and whether it stands."""
        p = np.argwhere(thing.foot) - BASE - thing.at
        long = np.linalg.eigh(p.T @ p)[1][:, 1]
        long = long * np.sign(((p @ long) ** 3).sum() or 1)  # the same end first, if they differ
        turn = np.degrees(np.arctan2(long[1], long[0]))
        return [*((where - thing.at) @ np.c_[long, along(turn + 90)]).round(), round((jaws - turn) % 180), bool(thing.high > FLAT)]

    def luck(self, name, grip):
        """What it learnt from its earlier grips of that thing (mm): how much better this one is than it looks, because ones like it held or missed."""
        out = 0
        for *at, jaws, stood, held in self.met.get(name, {}).get("grips", []):
            off = np.hypot(np.linalg.norm(np.subtract(grip[:2], at)) / 8, turned(2 * (grip[2] - jaws)) / 2 / 20)
            out += (stood == grip[3]) * (15 if held else -30) * np.exp(-off ** 2 / 2)
        return np.clip(out, -60, 40)

    def learn(self, held):
        """Remembers how its last grip went."""
        known = self.met.setdefault(self.took.name, dict(note="", size=None)).setdefault("grips", [])
        if known and known[-1] is self.took.grip:  # it slipped later on
            known.pop()
        self.took.grip[4:] = [held]
        known.append(self.took.grip)
        del known[:-30]

    def grip(self, name, at=None):
        """The two points for Hands.pick(), and how far over the desk to take it (mm)."""
        if self.hands.holding():
            raise Refused("it is holding something already: put that down first")
        thing = self.find(name, at)
        self.around(thing)
        bare = self.bare | grow(thing.seen, ROOM)
        why = "its narrow parts are out of reach, too wide for the jaws, or without room for a finger on each side"
        good = []
        for off, where, jaws, wide in self.grips(thing, bare | self.paper):
            on, across = self.on(thing, where, jaws), abs(turned(2 * (jaws - np.degrees(np.arctan2(where[1], where[0])) - 90))) < 30
            lean = across * (LEAN if thing.high > STANDS else FURTHER if np.hypot(*where) > STRAIGHT - 20 else 0)
            good.append((off - self.luck(name, on) - lean, where, jaws, wide, lean, on))
        for _, where, jaws, wide, lean, on in sorted(good, key=lambda g: g[0])[:12]:
            up = max(0, thing.high / 2 - 5 if lean == LEAN else thing.high - PALM)
            try:
                rows, turn = self.hands.down(where, jaws, wide / 2 + ROOM + NEAR + FINGER, up, lean=lean)
                self.hands.way(self.hands.home, rows[0])
            except Refused as no:
                why = no
                continue
            self.took = Took(thing, where, turn, wide, up, rows[0], self.bare, lean, name, on)
            half = (wide / 2 + ROOM) * along(jaws)
            return where - half, where + half, up
        raise Refused(f"I can't take the {name}: {why}")

    def spot(self, where, name, at=None, turn=None):
        """Where to let go of what grip() was for, how far over the desk (mm), and how far to turn it (deg), so that it lies `where` from that
        thing, and on nothing else."""
        thing, grip, jaws, wide, up, over, then, lean = self.took[:8]
        there, bare = self.find(name, at), self.bare | grow(thing.seen, ROOM) if self.bare is then else self.bare
        if where == "on":
            up, free = up + max(0, there.high), bare | grow(there.seen | self.paper, ROOM)
            self.around(thing, there)
            self.was[name] = there
        else:
            free = bare | grow(self.paper, ROOM) if where == "at" else bare & ~there.seen
            self.around(thing)
        (c, s), x, y = along(jaws), self.x - grip[0], self.y - grip[1]
        fingers = (np.abs(c * x + s * y) < wide / 2 + BESIDE) & (np.abs(c * y - s * x) < TIP / 2) & (up < 20)  # or they stay up there
        ahead = np.degrees(np.arctan2(grip[1], grip[0]))
        why, places = f"there is no free place for it {where} the {name}", []
        for by in TURNS if turn is None else [turn]:
            shape = moved(grow(thing.foot, GAP) | fingers, by, grip, np.array([160, 0]))
            x, y, w, h = cv2.boundingRect(np.uint8(shape))
            hits = cv2.filter2D(np.float32(~(free & self.inside)), -1, np.float32(shape[y:y + h, x:x + w]), anchor=(int(BASE[1] - x), int(160 + BASE[0] - y)))
            fits = np.argwhere(hits < .5) - BASE
            fits = fits[self.can(*fits.T, None if lean else jaws + by)]
            if lean:  # then it turns with the arm
                fits = fits[np.abs(turned(np.degrees(np.arctan2(*fits.T[::-1])) - ahead - by)) < 15]
            if len(fits):
                off = thing.at - grip
                far = lies(*(fits + off[0] * along(by) + off[1] * along(by + 90)).T, where, there)
                places.append((far.min() + abs(by) / TURNING, tuple(fits[far.argmin()]), by))
        for far, to, by in sorted(places):
            if far < np.inf:
                try:
                    rows, _ = self.hands.down(to, jaws + by, wide / 2 + FINGER, up, True, lean)
                    self.hands.way(over, rows[0])
                    self.hands.way(rows[0], self.hands.home)
                    return np.array(to), up, by
                except Refused as no:
                    why = f"{no}, for a place {where} the {name}"
        raise Refused(why)

    def landed(self, to, turn):
        """Where what was taken will lie then."""
        return moved(self.took.thing.foot, turn, self.took.at, np.asarray(to))

    def wrong(self, name, where, other):
        """The pixel of what doesn't lie like that, if anything. name: also "every pen"."""
        one = name.removeprefix("every ")
        for thing in one != name and self.things(one) or [self.find(one)]:
            if not self.so(one, where, other, at := self.pixel(thing)):
                return at

    def so(self, name, where, other, at=None):
        """Does it lie there?"""
        thing = self.find(name, at)
        hidden = where == "on" and isinstance(other, str) and not self.things(other) and self.was.get(other)  # by what lies on it
        return bool(np.isfinite(lies(*thing.at, where, hidden or self.find(other), give=15)))
