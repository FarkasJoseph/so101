"""Works out how to take things and where they fit, from what sight.py sees: geometry with their outlines, and nothing about any thing in particular.
Nothing in here moves the arm: server.py does, with take() and put().
"""
import contextlib
from collections import namedtuple

import cv2
import numpy as np

from eyes import REACH
from hands import FINGER, NEAR, PRESS, UP, WIDEST, Refused, along, turned
from sight import ANY, BASE, DESK, FLAT, HAND, HARDLY, HIGH, ITSELF, LOW, PAPER, SHAPE, SURE, Sight, cell, grow

ROOM, TIP, BESIDE, GAP = 4, 14, 24, 8  # mm: what an outline can be off, how wide a fingertip is, what it needs beside a thing, and what stays free around one
PALM = 40  # mm: how much of a tall thing fits between the fingers
STANDS, LEAN = 50, 40  # mm: from this height on it takes things with the gripper leaning that far (deg), if it can. That forgives more
FAR_OUT, FURTHER = 310, 50  # mm: things that lie beyond that it takes leaning that far (deg)
RANGE = {0: (110, 330), LEAN: (130, 380), FURTHER: (205, REACH)}  # mm: how near its base and how far out it can take things or put them, leaning that far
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
    be off. 0 is for planning: then `on` it is not at its very edge."""
    u, v = np.subtract(x, there.at[0]), np.subtract(y, there.at[1])
    far, way = np.hypot(u, v), where.removeprefix("far ")

    def under():
        """Where the other one lies. Something on it may hide its middle."""
        return cv2.fillConvexPoly(np.zeros(SHAPE, np.uint8), cv2.convexHull(np.argwhere(there.foot)[:, ::-1]), 1)
    if way == "on":
        top = under()
        so = (grow(top, max(0, int(there.high / 5))) if give else ~grow(1 - top, ROOM))[cell(x, y)]  # up there it sees worse
    elif way == "at":
        so = far < 15 + give
    elif way == "next to":
        so = (far < 60 + 2 * np.sqrt(there.foot.sum())) & (under()[cell(x, y)] == 0)  # what lies on it isn't beside it
    elif way == "away from":
        so = far > 80 + 2 * np.sqrt(there.foot.sum()) - give
    elif way in WAYS:
        so = (np.abs(turned(np.degrees(np.arctan2(v, u)) - WAYS[way])) < 30 + give) & (under()[cell(x, y)] == 0)
    else:
        raise Refused(f"it doesn't know {where!r}, only on, next to, away from, {', '.join(WAYS)}, far left of and so on, and at a pixel")
    return np.where(so & (far > (FAR - give) * (way != where)), far, np.inf)


class Names(Sight):
    def __init__(self, hands, sim=None):
        super().__init__(sim)
        self.hands, self.took = hands, None
        hands.home = np.r_[0, UP, -50]  # there it hides nothing on the desk from the camera, and the wrist is about where it will be needed
        self.was = {}  # where things were that others were put on
        self.watch = None  # watch.py's, if there is a webcam

    def look(self, im, eye):
        self.tip = self.hands.tip()
        self.held = self.tip if self.hands.held else None
        super().look(im, eye)
        self.around()  # even if nothing has changed: grip() and spot() have left something out
        if self.watch is not None:
            self.watch.know(im, eye, [m for s, m in self.all(*ANY)], self.hand)

    def around(self, *but):
        """Has the arm mind everything tall except those things."""
        self.top = cv2.dilate(self.tops(*but), np.ones((2 * BODY + 1, 2 * BODY + 1), np.uint8))
        self.low = cv2.dilate(self.top, np.ones((31, 31), np.uint8)) == 0  # where it can come down, with some room to leave again
        self.hands.clear = lambda x, y, z: self.top[cell(x, y)] < max(z - OVER, 1)

    def tall(self, x, y):
        """How tall what stands around there is (mm), as far as the arm minds it."""
        return round(float(self.top[cell(x, y)]))

    def refuse(self, why):
        """Minds everything tall again, also what it would have taken: whoever asked may go on without another look."""
        self.around()
        raise Refused(why)

    def can(self, x, y, jaws, lean=0):
        """Can the gripper come down there, with its jaws along that direction, or leaning (deg)? Give or take 5 deg: Hands.down() knows for sure."""
        lo, hi, way = self.hands.kin.lo, self.hands.kin.hi, np.degrees(np.arctan2(y, x))
        wrist, far, (near, most) = -90 if lean else turned(jaws - way + 4.5), np.hypot(x, y), RANGE[lean]
        return self.low[cell(x, y)] & (lo[4] + 3 < wrist) & (wrist < hi[4] - 3) & (lo[0] < -way) & (-way < hi[0]) & (near < far) & (far < most)

    def grips(self, thing, bare):
        """[(how bad, where, direction of the jaws, width, how far to lean)] of the places where both fingers have room. Good is near its middle, narrow, and
        with sides that are parallel there."""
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
                    away = (b - a) / 2 + ROOM + NEAR + FINGER  # the fixed finger's place counts
                    lean = LEAN if thing.high > STANDS else FURTHER if np.hypot(*where) > FAR_OUT else 0
                    if abs(turned(2 * (jaws - np.degrees(np.arctan2(*where[::-1])) - 90))) > 30 or not self.can(*where, jaws, lean):  # then the jaws close across the way there
                        lean = 0
                    if len(ends) == 3 and np.ptp(ends, axis=0).max() < 8 and (b - a < 42 or thing.high > 10 and np.ptp(ends, axis=0).max() < 6) and (lean or any(self.can(*(where - away * along(j)), j) for j in (jaws, jaws + 180))):
                        out.append((np.hypot(*off) + (b - a) / 2 + 2 * np.ptp(ends, axis=0).sum() - lean, where, jaws, b - a, lean))
        return out

    def on(self, thing, where, jaws):
        """A grip as the thing has it, however that lies: how far along and across it from its middle (mm), the jaws' direction (deg), and whether it stands."""
        turn, _ = thing.way()
        return [*((where - thing.at) @ np.c_[along(turn), along(turn + 90)]).round(), round((jaws - turn) % 180), bool(thing.high > FLAT)]

    def luck(self, name, grip):
        """What it learnt from its earlier grips of that thing (mm): how much better this one is than it looks, because ones like it held or missed."""
        out = 0
        for *at, jaws, stood, held in self.met.get(name, {}).get("grips", []):
            off = np.hypot(np.linalg.norm(np.subtract(grip[:2], at)) / 8, turned(2 * (grip[2] - jaws)) / 2 / 20)
            out += (stood == grip[3]) * (15 if held else -30) * np.exp(-off ** 2 / 2)
        return np.clip(out, -60, 40)

    def learn(self, held):
        """Remembers how its last grip went. How wide the thing is between the jaws also speaks for what it is, see Sight.named()."""
        if held and self.hands.held and (it := min(self.lie, key=lambda o: np.linalg.norm(o["at"] - self.took.thing.at), default=None)):
            it["views"]["jaws"] = {name: 1 - min(*[abs(side - self.hands.held.wide) for side in self.size(name) or ()], 8, 8) / 2 for name in self.met if self.size(name)}
            self.settle(it)
        known = self.met.setdefault(self.took.name, dict(note="", size=None)).setdefault("grips", [])
        if known and known[-1] is self.took.grip:  # it slipped later on
            known.pop()
        self.took.grip[4:] = [held]
        known.append(self.took.grip)
        del known[:-30]

    def by_hand(self, x, y, turn, wide, up):
        """Remembers a grip that somebody else has worked out, as if grip() had: what lay there in the last picture, how it was taken, and that it held.
        Returns what it is called, if it goes by any name."""
        known = [(t, name) for name in {*self.met, *self.known} - {*DESK, *ANY, *PAPER, *HAND, *ITSELF} for t in self.things(name) if t.seen[cell(x, y)]]
        if known:
            thing, name = min(known, key=lambda k: k[0].foot.sum())  # a thing on a thing
            at = np.array([x, y])
            self.took = Took(thing, at, turn, wide, up, self.hands.home, self.bare, 0, name, self.on(thing, at, turn))
            return name

    def grip(self, name, at=None, only=None):
        """The two points for Hands.pick(), and how far over the desk to take it (mm). only: with the jaws along that direction (deg)."""
        if self.hands.holding():
            raise Refused("it is holding something already: put that down first")
        thing = self.find(name, at)
        self.around(thing)
        bare = self.bare | grow(thing.seen, ROOM)
        good = [(off - self.luck(name, on := self.on(thing, where, jaws)), where, jaws, *rest, on) for off, where, jaws, *rest in self.grips(thing, bare | self.paper) if only in (None, jaws)]
        if not good:
            wide, most = min(cv2.minAreaRect(np.argwhere(thing.foot).astype(np.float32))[1]), WIDEST - 2 * ROOM
            all_free = np.ones(SHAPE, bool)
            why = "something lies too close to it, so there is no room for a finger on each side"
            if not self.grips(thing, all_free):
                self.low = all_free  # around() makes it anew before each plan
                why = ("something tall stands too near to it, and the arm would run into that" if self.grips(thing, all_free) else
                       f"it is {wide:.0f} mm wide, and the jaws only fit around {most}" if wide > most else self.hands.beyond(*thing.at))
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
        self.refuse(f"I can't take the {name}: {why}")

    def cut(self, name, at=None):
        """Doesn't the desk's camera see such a thing there, or not all of it and of the room for the fingers beside it?"""
        if at is not None and not self.shown[cell(*self.eye.place(at, HIGH))]:
            return True
        things = self.things(name)
        return not things or not self.shown[grow((things[0] if at is None else self.find(name, at)).seen, BESIDE + ROOM)].all()

    def plan(self, name, at=None, then=None, turn=None):
        """grip(), and spot() after that if then says where: (where, name). So it takes nothing that it can't put there. From far out, or if the wrist can't
        turn it that far, it may only be for a place where it can take it once more."""
        grip = self.grip(name, at)
        try:
            return *grip, then and self.spot(*then, turn=turn)
        except Refused as no:
            if self.took.lean != FURTHER:
                if turn is None:
                    raise
                self.spot(*then)  # raises as well, if it doesn't fit there whichever way it is turned
                for jaws in range(0, 180, 10):  # taken another way, the wrist may be able to lay it down like that
                    with contextlib.suppress(Refused):
                        return *self.grip(name, at, jaws), self.spot(*then, turn=turn)
                self.grip(name, at)
            place, goals = self.room(100), self.turns(turn)
            for by in sorted(TURNS, key=lambda by: min(abs(by - goal) for goal in goals)):
                try:
                    return *grip, self.spot("at", place, turns=[by])
                except Refused:
                    pass
            raise no

    def turns(self, turn):
        """How far to turn what grip() was for (deg), so that it lies along `turn` then. None: anything that fits."""
        if turn is None:
            return TURNS
        now, same = self.took.thing.way()
        return [by for by in np.arange((turn - now) % same - 360, 181, same) if by > -180] if same > 1 else TURNS

    def spot(self, where, name, at=None, turn=None, turns=None):
        """Where to let go of what grip() was for, how far over the desk (mm), and how far to turn it (deg), so that it lies `where` from that
        thing, and on nothing else. turn: the direction it should lie along then, see Thing.way()."""
        thing, grip, jaws, wide, up, over, then, lean = self.took[:8]
        there, bare = self.find(name, at, where == "on"), self.bare | grow(thing.seen, ROOM) if self.bare is then else self.bare
        if where == "on":
            up, free = up + max(0, there.high), bare | grow(there.seen | self.paper, ROOM) | (self.high < there.high - 10)  # what is lower is in nobody's way
            self.around(thing, there)
            self.was[name] = there
        else:
            free = bare | grow(self.paper, ROOM) if where == "at" else bare & ~there.seen
            self.around(thing)
            if not np.isfinite(lies(self.x, self.y, where, there)[self.inside & (np.hypot(self.x, self.y) > RANGE[0][0])]).any():
                self.refuse(f"everything {where} the {name} is out of the arm's reach")
        flat = [there.seen, *there.layers] + [m for s, m in self.all(*PAPER) if s > SURE]
        lying = [m for s, m in self.all(*ANY) if s > SURE and all((m & p).sum() < .5 * (m | p).sum() for p in flat)  # and not the paper itself
                 and (where != "on" or np.percentile(self.high[m], 80) > there.high - 10)]
        free &= ~np.any([np.zeros(SHAPE, bool), *lying], 0) | grow(thing.seen, ROOM)
        (c, s), x, y = along(jaws), self.x - grip[0], self.y - grip[1]
        less = ROOM * (where == "on")  # paper is small: there it makes do with less room around it
        fingers = (np.abs(c * x + s * y) < wide / 2 + BESIDE - less) & (np.abs(c * y - s * x) < TIP / 2) & (up < 20)  # or they stay up there
        ahead = np.degrees(np.arctan2(grip[1], grip[0]))
        why, places = f"there is no free place for it {where} the {name}", []
        for by in turns or self.turns(turn):
            shape = moved(grow(thing.foot, GAP - less) | fingers, by, grip, np.array([160, 0]))
            x, y, w, h = cv2.boundingRect(np.uint8(shape))
            hits = cv2.filter2D(np.float32(~(free & self.inside)), -1, np.float32(shape[y:y + h, x:x + w]), anchor=(int(BASE[1] - x), int(160 + BASE[0] - y)))
            fits = np.argwhere(hits < .5) - BASE
            fits = fits[self.can(*fits.T, jaws + by, lean)]
            if lean:  # then it turns with the arm
                fits = fits[np.abs(turned(np.degrees(np.arctan2(*fits.T[::-1])) - ahead - by)) < 15]
            if len(fits):
                off = thing.at - grip
                far = lies(*(fits + off[0] * along(by) + off[1] * along(by + 90)).T, where, there)
                places.append((far.min() + abs(by) / TURNING, tuple(fits[far.argmin()]), by))
        for far, to, by in sorted(places):
            if far < np.inf:
                try:
                    rows, _ = self.hands.down(to, jaws + by, wide / 2 + FINGER, up - PRESS * bool(lean), True, lean)  # as place() will
                    self.hands.way(over, rows[0])
                    self.hands.way(rows[0], self.hands.home)
                    return np.array(to), up, by
                except Refused as no:
                    why = f"{no}, for a place {where} the {name}"
        self.refuse(why)

    def room(self, wide, x=220, y=0):
        """The pixel in the middle of an empty place for something that wide (mm), the nearest to (x, y). Around (220, 0) the arm can do the most."""
        free = (cv2.distanceTransform(np.uint8(self.bare), cv2.DIST_L2, 5) > wide / 2 + GAP) & self.can(self.x, self.y, 0, FURTHER)
        if not free.any():
            raise Refused(f"there is no empty place for something {wide:.0f} mm wide")
        far = np.where(free, np.hypot(self.x - x, self.y - y), np.inf)
        return self.pixel(np.array(np.unravel_index(far.argmin(), SHAPE)) - BASE)

    def landed(self, to, turn):
        """Where what was taken will lie then."""
        return moved(self.took.thing.foot, turn, self.took.at, np.asarray(to))

    def one(self, name):
        """What each of them is called: "pen" for "every pen". One that memory.py follows is itself."""
        return name if hasattr(name, "spot") else name.removeprefix("every ").removeprefix("all ")

    def wrong(self, name, where, other, turn=None):
        """The pixels of all that doesn't lie like that. [None] if it can't tell. name: also "every pen"."""
        one = self.one(name)
        try:
            return [at for thing in one != name and self.things(one) or [self.find(one)] if not self.so(one, where, other, turn, at := self.pixel(thing.at))]
        except Refused:  # it can't see one of them, or not which. move() will say so, after the others
            return [None]

    def so(self, name, where, other, turn=None, at=None):
        """Does it lie there, and along `turn`?"""
        thing, there, eye = self.whole(name, at), self.whole(other, pile=where == "on"), self.eye.at
        (x, y), (now, same) = thing.at, thing.way()
        if where == "on":  # so far up it seems to be further from the camera
            x, y = eye[:2] + (thing.at - eye[:2]) * (1 - max(0, there.high) / eye[2])
            if max(thing.high, LOW * np.percentile(self.high[thing.seen], 80)) < .7 * there.high:  # it lies beside it
                return False
        give = 3 if hasattr(name, "spot") else 15  # what memory.py puts back has to lie just as it did
        return bool(np.isfinite(lies(x, y, where, there, give)) and (turn is None or abs((now - turn + same / 2) % same - same / 2) < 15))

    def hides(self, name, at=None):
        """May the arm hide a part of that, where it is now?"""
        return bool((grow(self.cover(ITSELF, HARDLY), 10) & self.find(self.one(name) if isinstance(name, str) else name, at).seen).any())

    def whole(self, name, at=None, pile=False):
        """find(), but if something was put on that thing and hides a part of it: how it was before."""
        if isinstance(name, str) and (was := self.was.get(name)) and all((t.seen & grow(was.seen, 6)).sum() > .8 * t.seen.sum() for t in self.things(name)) and self.bare[was.seen].mean() < .5:
            return was
        return self.find(name, at, pile)
