"""Finds things on the desk by their names, and works out how to take them and where they fit. It knows no thing by heart and needs no
examples: SAM 3 outlines whatever a word means, and the rest is geometry with those outlines, on a map of the desk seen from above.
Nothing in here moves the arm: server.py does, with take() and put().

It needs vla/'s environment and an Nvidia card with 2 GB to spare. SAM 3's small text half: https://huggingface.co/vil-uob/sam3-litetext-s0
"""
import cv2
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from eyes import changes, level
from hands import FINGER, NEAR, WIDEST, Refused, along, turned

MODEL = "vil-uob/sam3-litetext-s0"  # 2 GB, downloaded the first time
SURE, HARDLY = .5, .2  # of 1: how sure it has to be of a thing that was asked for, and of one that is only in the way
DESK, PAPER, ANY, HAND = ("desk", "surface"), ("piece of paper",), ("object",), ("hand",)  # its words for what is bare, flat, in the way, and somebody's
SHAPE, BASE = (360, 640), np.array([20, 320])  # the map's size, a pixel for each mm ahead and across, and where the arm's base is on it
HIGH = 6  # mm over the desk, where outlines are read: right for things about a cm tall
ROOM, TIP, BESIDE, GAP = 4, 14, 24, 8  # mm: what an outline can be off, how wide a fingertip is, what it needs beside a thing, and what stays free around one
WAYS = {"in front of": 0, "left of": 90, "behind": 180, "right of": -90}  # deg, as the arm sees it: in front of a thing is further away from it
FAR = 125  # mm from middle to middle: far left of it, and not just left
TURNS, TURNING = range(-150, 181, 30), 4  # deg: how it may turn a thing to make it fit, and how many of them are as bad as being a mm further off


def middle(mask):
    return np.argwhere(mask).mean(0) - BASE


def moved(mask, turn, at, to):
    """The map with what was `at` (mm) moved `to`, and everything turned around it."""
    (x, y), (u, v), c, s = at + BASE, to + BASE, *along(turn)
    return cv2.warpAffine(np.uint8(mask), np.float32([[c, s, v - c * y - s * x], [-s, c, u + s * y - c * x]]), SHAPE[::-1], flags=cv2.INTER_NEAREST) > 0


def swung(p, turn):
    return p[0] * along(turn) + p[1] * along(turn + 90)


def grow(mask, mm):
    return cv2.dilate(np.uint8(mask), np.ones((2 * mm + 1, 2 * mm + 1), np.uint8)) > 0


def lies(x, y, where, there, give=30):
    """How far (mm) a thing with its middle at (x, y) is from that other one, if it lies `where` from it. Otherwise inf. give: deg."""
    u, v = np.subtract(x, middle(there)[0]), np.subtract(y, middle(there)[1])
    far, way = np.hypot(u, v), where.removeprefix("far ")
    if way == "on":
        hull = cv2.convexHull(np.argwhere(there)[:, ::-1])  # a thing on it may hide its middle
        i, j = [np.clip(np.rint(c), 0, n - 1).astype(int) for c, n in ((x + BASE[0], SHAPE[0]), (y + BASE[1], SHAPE[1]))]
        so = cv2.fillConvexPoly(np.zeros(SHAPE, np.uint8), hull, 1)[i, j] > 0
    elif way == "at":
        so = far < 25
    elif way == "next to":
        so = far < 60 + 2 * np.sqrt(there.sum())
    elif way in WAYS:
        so = np.abs(turned(np.degrees(np.arctan2(v, u)) - WAYS[way])) < give
    else:
        raise Refused(f"it doesn't know {where!r}, only on, next to, {', '.join(WAYS)}, far left of and so on, and at a pixel")
    return np.where(so & (far > FAR * (way != where)), far, np.inf)


class Names:
    def __init__(self, hands):
        self.hands = hands
        self.words = AutoProcessor.from_pretrained(MODEL)
        self.net = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
        self.x, self.y = np.mgrid[:SHAPE[0], :SHAPE[1]] - BASE[:, None, None]
        self.inside = (np.hypot(self.x, self.y) < 330) & (self.x > 0)
        self.im, self.before = None, None  # the picture that it knows all about, and the one from a second ago
        self.took = None  # what grip() was for last: its outline, where the jaws take it, their direction, its width there, and what is bare without it
        self.bad = []  # where the jaws missed, until something changes

    def look(self, im, eye):
        """Has the network look at a new picture of the desk, unless nothing has changed on it."""
        if self.im is not None and eye is self.eye and not changes(self.im, im, eye.reach()):
            return
        self.eye, x, y = eye, self.x, self.y
        z = level(self.hands.desk, x.ravel(), y.ravel()) + HIGH
        self.map = np.float32(self.eye.pixel(np.c_[x.ravel(), y.ravel(), z])).reshape(*SHAPE, 2)
        with torch.inference_mode():
            pixels = self.words(images=im[..., ::-1].copy(), return_tensors="pt").pixel_values
            self.seen = self.net.get_vision_features(pixels.to("cuda", torch.float16))
        self.im, self.known, self.bad = im, {}, []
        self.desk = self.cover(DESK, SURE) & ~self.cover(ANY, HARDLY)
        self.flat, self.hand = self.cover(PAPER, SURE), (self.cover(HAND, SURE) & self.inside).any()

    def glance(self, im, eye):
        """Once a second while the arm is idle: looks as soon as the desk is quiet, so that the next job can begin at once."""
        if self.before is not None and not changes(self.before, im, eye.reach()):
            self.look(im, eye)
        self.before = im

    def all(self, name):
        """[(how sure, outline)] of what that name fits, the surest first."""
        if name not in self.known:
            x = self.words(text=[name], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = self.net(vision_embeds=self.seen, input_ids=x.input_ids, attention_mask=x.attention_mask)
            got = self.words.post_process_instance_segmentation(out, threshold=HARDLY, mask_threshold=.5, target_sizes=[self.im.shape[:2]])[0]
            maps = [cv2.remap(m.cpu().numpy().astype(np.uint8), self.map, None, cv2.INTER_NEAREST) > 0 for m in got["masks"]]
            self.known[name] = sorted([(float(s), m) for s, m in zip(got["scores"], maps) if (m & self.inside).sum() > 60], key=lambda t: -t[0])
        return self.known[name]

    def cover(self, names, sure):
        """Everything that any of those names fits."""
        return np.any([np.zeros(SHAPE, bool), *[m for name in names for s, m in self.all(name) if s > sure]], axis=0)

    def find(self, name, at=None):
        """The outline of that thing, or a small disc around a pixel. at: the pixel it is near, for when there are several."""
        if not isinstance(name, str):
            x, y = self.eye.place(name, HIGH)
            return np.hypot(self.x - x, self.y - y) < 10
        got = [m for s, m in self.all(name) if s > SURE and self.inside[tuple(np.int32(middle(m) + BASE))]]
        if not got:
            raise Refused(f"I can't see any {name} within reach")
        if len(got) > 1 and at is None:
            raise Refused(f"there are {len(got)} things that could be the {name}, around the pixels {', '.join(map(str, self.where(name)))}: say which with `at`")
        return min(got, key=lambda m: 0 if at is None else np.linalg.norm(middle(m) - self.eye.place(at, HIGH)))

    def where(self, name):
        """The pixels in the middle of each."""
        spots = [middle(m) for s, m in self.all(name) if s > SURE]
        return [tuple(int(v) for v in self.eye.pixel([x, y, level(self.hands.desk, x, y) + HIGH])) for x, y in spots]

    def bare(self, *but):
        """Where the desk is bare, or has nothing on it but those things."""
        return self.desk | grow(np.any(but, 0), ROOM)

    def can(self, x, y, jaws):
        """Can the arm have its jaws along that direction (deg) there? Give or take 5 deg: Hands.down() knows for sure."""
        lo, hi, way = self.hands.kin.lo, self.hands.kin.hi, np.degrees(np.arctan2(y, x))
        wrist = turned(jaws - way + 4.5)
        return (lo[4] + 3 < wrist) & (wrist < hi[4] - 3) & (lo[0] < -way) & (-way < hi[0]) & (np.abs(np.hypot(x, y) - 220) < 110)

    def grips(self, thing, bare):
        """[(where, direction of the jaws, width)] of the places where both fingers have room, the best first: near its middle, narrow, and
        with sides that are parallel there."""
        at, to, out = middle(thing), np.array([150, 0]), []
        for jaws in range(0, 180, 10):
            flat, room = [moved(m, -jaws, at, to) for m in (thing, bare & ~thing)]  # now the jaws close along x
            thick, room = cv2.dilate(np.uint8(flat), np.ones((1, TIP))), cv2.erode(np.uint8(room), np.ones((1, TIP)))
            for col in range(BASE[1] - 100, BASE[1] + 101, 3):
                for a, b in np.flatnonzero(np.diff(np.r_[0, thick[:, col], 0])).reshape(-1, 2):
                    if not 4 < b - a <= WIDEST - 2 * ROOM or a < BESIDE or not (room[a - BESIDE:a - 1, col].all() and room[b + 1:b + BESIDE, col].all()):
                        continue
                    ends = [s[[0, -1]] + a for c in (col - TIP // 2 + 1, col, col + TIP // 2 - 1) if len(s := np.flatnonzero(flat[a:b, c]))]
                    off = np.array([(a + b - 1) / 2, col]) - BASE - to
                    where = at + off[0] * along(jaws) + off[1] * along(jaws + 90)
                    if len(ends) == 3 and (self.can(*where, jaws) or self.can(*where, jaws + 180)):
                        out.append((np.hypot(*off) + (b - a) / 2 + 2 * np.ptp(ends, axis=0).sum(), where, jaws, b - a))
        return [g[1:] for g in sorted(out, key=lambda g: g[0])]

    def grip(self, name, at=None):
        """The two points (mm) for Hands.pick()."""
        thing = self.find(name, at)
        why = "its narrow parts are out of reach, too wide for the jaws, or without room for a finger on each side"
        good = [g for g in self.grips(thing, self.bare(thing) | self.flat) if all(np.linalg.norm(g[0] - p) > 12 for p in self.bad)]
        for where, jaws, wide in good[:12]:
            try:
                _, turn = self.hands.down(where, jaws, wide / 2 + ROOM + NEAR + FINGER, 0)
            except Refused as no:
                why = no
                continue
            self.took = thing, where, turn, wide, self.bare(thing)
            half = (wide / 2 + ROOM) * along(jaws)
            return where - half, where + half
        raise Refused(f"I can't take the {name}: {why}")

    def spot(self, where, name, at=None, turn=None):
        """Where to let go of what grip() was for (mm), and how far to turn it (deg), so that it lies `where` from that thing, and on nothing else."""
        (thing, grip, jaws, wide, bare), there = self.took, self.find(name, at)
        free = self.inside & (bare | grow(there, ROOM) if where == "on" else bare | grow(self.flat, ROOM) if where == "at" else bare & ~there)
        fingers = (np.abs((self.x - grip[0]) * along(jaws)[0] + (self.y - grip[1]) * along(jaws)[1]) < wide / 2 + BESIDE) & (
            np.abs((self.y - grip[1]) * along(jaws)[0] - (self.x - grip[0]) * along(jaws)[1]) < TIP / 2)
        why, places = f"there is no free place for it {where} the {name}", []
        for by in TURNS if turn is None else [turn]:
            shape = moved(grow(thing, GAP) | fingers, by, grip, np.array([160, 0]))
            x, y, w, h = cv2.boundingRect(np.uint8(shape))
            hits = cv2.filter2D(np.float32(~free), -1, np.float32(shape[y:y + h, x:x + w]), anchor=(int(BASE[1] - x), int(160 + BASE[0] - y)))
            fits = np.argwhere(hits < .5) - BASE
            fits = fits[self.can(*fits.T, jaws + by)]
            if len(fits):
                u, v = fits.T + swung(middle(thing) - grip, by)[:, None]
                far = lies(u, v, where, there)
                places.append((far.min() + abs(by) / TURNING, tuple(fits[far.argmin()]), by))
        for far, to, by in sorted(places):
            if far < np.inf:
                try:
                    self.hands.down(to, jaws + by, wide / 2 + FINGER, 0, exact=True)
                    return np.array(to), by
                except Refused as no:
                    why = f"{no}, for a place {where} the {name}"
        raise Refused(why)

    def so(self, name, where, other):
        """Does it lie there?"""
        return bool(np.isfinite(lies(*middle(self.find(name)), where, self.find(other), give=45)))
