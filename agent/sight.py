"""What is on the desk, from one picture. SAM 3 outlines whatever a word means, and Depth Anything sees how tall things are. All of it lands on a map
of the desk seen from above, a pixel for each mm. Nothing in here knows any thing by heart.

It needs vla/'s environment and an Nvidia card with 3 GB to spare. The first time it downloads SAM 3's small text half (2 GB,
https://huggingface.co/vil-uob/sam3-litetext-s0) and https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (100 MB).
"""
import copy
import threading
from contextlib import contextmanager
from itertools import batched

import cv2
import numpy as np
import torch
from transformers import AutoModel, AutoModelForDepthEstimation, AutoProcessor

from eyes import REACH, changes, level
from hands import Refused, along

SAM, DEPTH = "vil-uob/sam3-litetext-s0", "depth-anything/Depth-Anything-V2-Small-hf"
SURE, HARDLY = .5, .2  # of 1: how sure it has to be of a thing that was asked for, and of one that is only in the way
DESK, ANY, PAPER, HAND, ITSELF = ("desk", "surface"), ("object",), ("piece of paper",), ("hand",), ("robot arm",)  # what it calls these
SHAPE, BASE = (360, 640), np.array([20, 320])  # the map's size, mm ahead and across, and where the arm's base is on it
PLAIN = ("small box", "bottle", "can", "cup", "jar", "bowl", "tube", "bag", "wallet", "pen", "tool", "card", "book", "ball", "toy", "fruit", "stone", "coin", "keychain", "cable", "cloth",
         "electronic device")  # what most things on a desk could be called
HIGH = 6  # mm over the desk: the map is right for things about that high
READS = .65  # of the heights that the network sees are true, on the arm itself
LOW = .8  # and to take a thing it goes by that much of its height: too low does little harm, and too high makes it miss
FLAT = 30  # mm: the arm needn't mind what is lower
QUICK = 672  # pixels: things look so large to the wrist's camera that this does, and it takes 0.2 s where SAM 3's own 1008 takes 0.5
WRONG = 20  # mm at most between where a thing is and where it was thought to be


def cell(x, y):
    """Where a place (mm from the arm's base) is on the map. Takes one or many."""
    return tuple(np.clip(np.rint(v + b), 0, n - 1).astype(int) for v, b, n in zip((x, y), BASE, SHAPE))


def grow(mask, mm):
    return cv2.dilate(np.uint8(mask), np.ones((2 * mm + 1, 2 * mm + 1), np.uint8)) > 0


def solid(mask):
    """Without specks: a few pixels far away would stretch its outline over half the desk."""
    _, parts, sizes, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    areas = sizes[1:, cv2.CC_STAT_AREA]
    return np.isin(parts, 1 + np.flatnonzero(areas > .1 * max(areas, default=0)))


class Thing:
    """Something on the desk."""
    layers = ()  # the outlines of what it is made of, if it is a pile

    def __init__(self, seen, high, camera, sure=False):
        """seen: its outline on the map, as the camera sees it. high: how tall it is (mm), and whether that is sure. camera: where that is (mm)."""
        self.seen, self.camera, (x, y) = (seen := solid(seen)), camera, camera[:2] + BASE

        def foot(high):
            """What it stands on, if it is that tall: its top seems further from the camera than that."""
            s = (camera[2] - HIGH) / (camera[2] - max(HIGH, high))
            both = seen & (cv2.warpAffine(np.uint8(seen), np.float32([[s, 0, (1 - s) * y], [0, s, (1 - s) * x]]), SHAPE[::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0)
            return both if both.sum() > 60 else seen

        def long(high):
            """How much deeper than wide that is, for the camera."""
            p = np.argwhere(foot(high)) - (x, y)
            out = p.mean(0) / np.linalg.norm(p.mean(0))
            return abs(np.ptp(p @ out) - np.ptp(p @ (-out[1], out[0])))
        self.high = high if sure or high < FLAT else min(high * np.linspace(1, 1.5, 11), key=long)  # most tall things have a foot that is about as deep as wide
        self.foot = foot(self.high)
        self.at = np.argwhere(self.foot).mean(0) - BASE  # the middle of that (mm)

    def way(self):
        """Which way it lies: the direction of its long side (deg from x towards y), to its thin end if it has one. And how far one can turn it until it looks
        the same again."""
        p = np.argwhere(self.foot) - BASE - self.at
        (short, long), sides = np.linalg.eigh(p.T @ p / len(p))
        if long < 1.7 * short:  # about as long as wide
            _, (a, b), turn = cv2.minAreaRect(np.argwhere(self.foot).astype(np.float32))
            return turn, 90 if len(p) > .88 * a * b else 1  # or it is round
        skew = ((p @ sides[:, 1]) ** 3).mean() / long ** 1.5
        x, y = sides[:, 1] * (-1 if skew < 0 else 1)
        return np.degrees(np.arctan2(y, x)), 360 if abs(skew) > .15 else 180  # .5 for scissors, .7 for a compass on a key ring, and up to .05 for an eraser

    def outline(self):
        """How it lies, in numbers: see server.py's outline()."""
        turn, same = self.way()
        long, wide = np.ptp(np.argwhere(self.foot) @ np.c_[along(turn), along(turn + 90)], axis=0) + 1
        out = dict(x=self.at[0], y=self.at[1], long=long, wide=wide, high=self.high, turn=turn, same=same)
        if self.high > FLAT:  # the top is what is furthest from the camera, and as deep as all of it is wide, if it is about round: a cup's foot is narrower
            p = np.argwhere(self.seen) - BASE - self.camera[:2]
            away = p.mean(0) / np.linalg.norm(p.mean(0))
            side = np.array([-away[1], away[0]])
            low, high = np.percentile(p @ side, (.5, 99.5))
            top = ((p @ away).max() - (high - low) / 2) * away + (low + high) / 2 * side
            out |= dict(zip(("top_x", "top_y"), self.camera[:2] + top * (self.camera[2] - self.high) / (self.camera[2] - HIGH)))
        return {k: round(float(v)) for k, v in out.items()}

    def misfit(self, sides):
        """How far its foot is from what it would be, for a thing with those three sides (mm) that is as tall as this one."""
        rest = sorted(sides)
        rest.remove(self.high)
        return np.abs(np.sort(cv2.minAreaRect(np.argwhere(self.foot).astype(np.float32))[1]) - rest).sum()


def times(n, x):
    """The same n times over, for n words that are asked for at once."""
    return x.expand(n, *x.shape[1:]) if hasattr(x, "expand") else tuple(times(n, y) for y in x)


class Sight:
    asked = ()  # the names that somebody has asked for since the last picture came in
    known = {}  # what all() has found in it, by name

    def __init__(self, sim=None):
        """sim: a simulated desk, table.py's. Its plain pictures mean nothing to the depth network, but it knows how near things are."""
        self.sim = sim
        self.words = AutoProcessor.from_pretrained(SAM)
        self.sam = AutoModel.from_pretrained(SAM, dtype=torch.float16).to("cuda").eval()
        less, n = copy.deepcopy(self.sam.config), QUICK // 14
        less.vision_config.backbone_config.image_size, less.vision_config.backbone_feature_sizes = QUICK, [[4 * n] * 2, [2 * n] * 2, [n] * 2]
        self.quick = AutoProcessor.from_pretrained(SAM), AutoModel.from_pretrained(SAM, config=less, dtype=torch.float16)
        self.quick[0].image_processor.size = dict(height=QUICK, width=QUICK)
        self.quick[1].load_state_dict(self.sam.state_dict(), assign=True)  # the same weights, not a second time
        self.quick[1].to("cuda").eval()
        self.read = None, None  # the picture that it has read last, and what came of it
        self.depth = sim or AutoModelForDepthEstimation.from_pretrained(DEPTH, dtype=torch.float16).to("cuda").eval()
        self.x, self.y = np.mgrid[:SHAPE[0], :SHAPE[1]] - BASE[:, None, None]
        self.inside = (np.hypot(self.x, self.y) < REACH) & (self.x > 0)
        self.im, self.before = None, None  # the picture that it knows all about, and the one from a second ago
        self.looking = threading.Lock()  # one look at a time
        self.held = None  # where the arm has hold of something (mm): that can look like a hand
        self.tip = None  # where its fingertips were at the last look (mm)
        self.pointed = {}  # {name: outline}: what called() was shown, and where the arm has put things
        self.wide = None  # the things that wider() has found, until the next look
        self.met = {}  # {name: dict(note, size: its three sides (mm), word: what the finder knows it by, looks, grips)}, of the things it knows something about

    def look(self, im, eye):
        """Takes a new picture in, unless nothing has changed on the desk. Returns whether it did."""
        if self.im is not None and self.wide is None and eye is self.eye and not changes(self.im, im, eye.reach()) and self.steady(im):
            return False
        self.im, self.wide = None, None  # no picture, until it is through with this one
        self.asked = {*self.asked, *[name for name, found in self.known.items() if found and min(self.size(name) or [0]) > FLAT]}  # it has to know where that is now
        self.through(eye)
        self.see(im)
        self.bare = cv2.morphologyEx(np.uint8(self.cover(DESK, SURE) & ~self.cover(ANY, HARDLY)), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0  # without specks
        self.paper, self.hand = self.cover(PAPER, SURE), self.reaching()
        self.high = self.heights(self.near(im))
        for name, found in self.known.items():  # the camera sees right through a clear cup
            for sure, mask in found:
                if sure > SURE and self.size(name):
                    self.high[mask], self.bare[mask] = np.maximum(self.high[mask], min(self.size(name))), False
        self.im = im
        return True

    def steady(self, im):
        """Is the desk as bright as in the last picture, everywhere? changes() doesn't mind that, but then a dark thing on a dark desk could come and go."""
        off = cv2.absdiff(cv2.blur(self.im, (9, 9)), cv2.blur(im, (9, 9))).max(2)
        return (off * self.eye.reach()).max() < 35

    def through(self, eye):
        """From now on pictures are from there."""
        x, y = self.x.ravel(), self.y.ravel()
        places = np.c_[x, y, level(eye.desk, x, y) + HIGH]
        self.eye, self.ahead = eye, ((places - eye.at) @ eye.R[:, 2]).reshape(SHAPE)
        self.map = np.float32(np.where(self.ahead[..., None] > 20, eye.pixel(places).reshape(*SHAPE, 2), -1))  # what is behind it is in no picture
        self.shown = (self.map > 0).all(2) & (self.map < eye.size).all(2)

    @contextmanager
    def other(self, im, eye, *names):
        """For a while all() and find() go by another picture than the last look()'s, from there. The rest stays as it was. names: what will be asked for in it."""
        with self.looking:
            before = self.eye, self.ahead, self.map, self.shown, self.seen, self.known, self.asked, self.words, self.sam
            try:
                if eye.bent:  # the wrist's
                    self.words, self.sam = self.quick
                if eye is not self.eye:
                    self.through(eye)
                self.asked = names
                self.see(im)
                yield
            finally:
                self.eye, self.ahead, self.map, self.shown, self.seen, self.known, self.asked, self.words, self.sam = before

    def close(self, im, eye, name, near):
        """The thing of that name nearest to there, by a picture from the wrist's camera."""
        with self.other(im, eye, name):
            found = [Thing(m, min(self.size(name) or [HIGH]), eye.at, True) for s, m in self.all(name) if s > SURE]
        if not found:
            raise Refused(f"the wrist's camera can't see any {name} from here")
        return min(found, key=lambda t: np.linalg.norm(t.at - near))

    def round(self, im, eye, name):
        """How all of that name lies in a picture from the wrist's camera, the nearest to the arm first: as Thing.outline() says it, but also where the desk's camera
        and the map end. whole: whether it is all in the picture. alone: whether none of the others touches it. beside: how the things of any other kind lie that are near."""
        high = np.median([t.high for t in self.things(name)] or [HIGH])  # by the desk's camera: taken for flat, a brick would seem 8 mm too far out
        size, out = sorted(self.size(name) or [max(HIGH, high)]), []
        high, soft = size[0], bool(self.met.get(name, {}).get("soft"))
        with self.other(im, eye):
            named, things, desk = self.fits_in([name, *ANY, DESK[0]])
        masks = [m for s, m in named if s > SURE and m.sum() > 200 and self.its(name, m > 0, im)]

        def edge_and_box(m):
            """Its edge in the picture, and the rectangle that it covers on the desk (mm)."""
            edge = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
            top, foot = [cv2.convexHull(np.float32([eye.place(p, z) for p in edge[::len(edge) // 60 + 1]])) for z in (high, 0)]
            shared, both = cv2.intersectConvexConvex(top, foot)  # its sides stick out towards the camera in one, and away from it in the other
            return edge, cv2.minAreaRect(both if shared > 60 else top)

        def is_as_large(long, wide):
            return len(size) < 3 or -12 < long - size[2] < 7 and -6 < wide - size[1] < 5  # round edges get lost
        if len(size) == 3:  # what is that much broader is something else, even where it stands nearer to the camera
            masks = [m for m in masks if min(edge_and_box(m)[1][1]) < 2 * size[1]]
        # all that isn't desk is a thing too, whatever it is called: SAM 3 knows no domino by its blank back
        bare = np.any([m > 0 for s, m in desk if s > HARDLY] or [np.ones(im.shape[:2], bool)], 0) | (cv2.dilate(np.max([np.zeros(im.shape[:2], np.uint8), *masks], 0), np.ones((9, 9))) > 0)
        _, parts, sizes, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8(~bare), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)))
        things = [m for s, m in things if m.sum() > 200] + [np.uint8(parts == i + 1) for i in np.flatnonzero(sizes[1:, cv2.CC_STAT_AREA] > 200)]
        rest = []
        for m in things:
            if m.sum() < m.size / 12 and not any((m & o).any() for o in masks):  # larger than that is the gripper itself
                edge, box = edge_and_box(m)
                full = m.sum() > .85 * np.prod(cv2.minAreaRect(edge)[1])  # which a ring isn't
                if len(size) == 3 and full and is_as_large(max(box[1]), min(box[1])) and self.its(name, m > 0, im, box[1]):
                    masks.append(m)
                else:
                    rest.append((m, box))
        rest = [box for m, box in rest if not any((m & o).any() for o in masks)]
        for m in masks:
            edge, box = edge_and_box(m)
            (x, y), (long, wide), turn = box
            if np.hypot(x, y) < 70:  # the arm's own foot
                continue
            if long < wide:
                long, wide, turn = wide, long, turn + 90
            whole = bool(edge.min() > 3 and (edge.max(0) < np.array(eye.size) - 4).all())
            lies = {k: round(float(v)) for k, v in dict(x=x, y=y, long=long, wide=wide, high=high, turn=(turn + 90) % 180 - 90, same=180).items()}
            fits = is_as_large(long, wide)
            beside = [dict(x=round(b[0][0]), y=round(b[0][1]), long=round(max(b[1])), wide=round(min(b[1])), high=high, turn=round(b[2] + 90 * (b[1][0] < b[1][1])))
                      for b in rest if np.hypot(b[0][0] - x, b[0][1] - y) < 60 + max(b[1]) / 2]
            out.append((lies | dict(whole=whole, fits=fits, soft=soft, beside=beside), (box[0], (box[1][0] + 5, box[1][1] + 5), box[2])))
        for lies, box in out:
            lies["alone"] = not any(cv2.rotatedRectangleIntersection(box, other)[0] for _, other in out if other is not box)
        return sorted([lies for lies, _ in out], key=lambda o: np.hypot(o["x"], o["y"]))

    def wider(self, im, eye, name):
        """Until the next look, all of that name in a picture from the wrist's camera counts too, and so does the bare desk in it that the desk's camera can't see."""
        with self.other(im, eye, name, *DESK, *ANY):
            found, bare = [t for t in self.all(name) if t[0] > SURE], self.cover(DESK, SURE) & ~self.cover(ANY, HARDLY)
        same = [any((m & o).any() for _, o in found) for _, m in self.all(name)]  # these are cut off here, and whole there
        lay = np.any([np.zeros(SHAPE, bool), *[grow(m, 4) for (_, m), is_same in zip(self.all(name), same) if is_same]], 0)  # which isn't something beside it
        self.bare |= bare & ~self.shown | lay
        self.known[name] = sorted(found + [t for t, is_same in zip(self.all(name), same) if not is_same], key=lambda t: -t[0])
        self.wide = [Thing(m, min(self.size(name)), eye.at, True) for _, m in found]

    def bare_at(self, im, eye, places):
        """Whether a picture from the wrist's camera shows bare desk at each of those places (mm). None: it doesn't show that place."""
        with self.other(im, eye):
            desk = np.any([np.zeros(im.shape[:2], bool), *[m > 0 for got in self.fits_in(DESK) for s, m in got if s > SURE]], axis=0)
        x, y = np.asarray(places, float).T
        u, v = np.rint(eye.pixel(np.c_[x, y, level(eye.desk, x, y)])).astype(int).T
        shown = (u >= 0) & (v >= 0) & (u < eye.size[0]) & (v < eye.size[1])
        return [bool(desk[j, i]) if s else None for i, j, s in zip(u, v, shown)]

    def closer(self, im, eye, name, was):
        """How far that thing is from where it was thought to be (mm), by a picture from the wrist's camera, which may miss a part of it."""
        with self.other(im, eye, name, *ITSELF):
            found = [Thing(m, was.high, eye.at, True).foot for s, m in self.all(name) if s > SURE]
            open = self.shown & ~grow(self.cover(ITSELF, HARDLY), 3)
        (i, j), (h, w) = [f(np.argwhere(was.foot), axis=0) for f in (np.min, np.ptp)]
        if not found or i < WRONG or j < WRONG:
            return np.zeros(2)
        shape = np.float32(was.foot[i:i + h + 1, j:j + w + 1])

        def under(mask):
            """How much of that shape is on the mask, for each shift of it."""
            return cv2.matchTemplate(np.float32(mask)[i - WRONG:i + h + 1 + WRONG, j - WRONG:j + w + 1 + WRONG], shape, cv2.TM_CCORR)
        fits = [both / (under(open) + (m & open).sum() - both) for m in found for both in [under(m & open)]]  # as a part of all that either covers
        best = max(fits, key=np.max)
        return np.array(np.unravel_index(best.argmax(), best.shape)) - WRONG if best.max() > .6 else np.zeros(2)

    def see(self, im):
        """The picture that all() goes by from now on. What was asked for in the last one it finds right away, some words at once: that takes a third of the time."""
        self.known = {}
        if self.read[0] is not im:
            with torch.inference_mode():
                self.read = im, self.sam.get_vision_features(self.words(images=im[..., ::-1].copy(), return_tensors="pt", device="cuda").pixel_values.to("cuda", torch.float16))
        self.seen = self.read[1]
        for names in batched(self.asked, 4):  # more at once is hardly quicker, and fills the card
            self.ask(names)
        self.asked = ()

    def fits_in(self, names):
        """[(how sure, outline)] of what each of those names fits, by SAM 3, in the picture itself."""
        x = self.words(text=[self.met.get(name, {}).get("word") or name for name in names], padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = self.sam(vision_embeds=type(self.seen)(**{k: times(len(names), v) for k, v in self.seen.items()}), input_ids=x.input_ids, attention_mask=x.attention_mask)
        return [[(float(s), m.cpu().numpy().astype(np.uint8)) for s, m in zip(got["scores"], got["masks"])]
                for got in self.words.post_process_instance_segmentation(out, threshold=HARDLY, mask_threshold=.5, target_sizes=[self.eye.size[::-1]] * len(names))]

    def ask(self, names):
        """Has SAM 3 outline what each of those names fits, for all()."""
        for name, got in zip(names, self.fits_in(names)):
            maps = [(s, cv2.remap(m, self.map, None, cv2.INTER_NEAREST) > 0) for s, m in got]
            self.known[name] = sorted([(s, m) for s, m in maps if (m & self.inside).sum() > 60], key=lambda t: -t[0])

    def reaching(self):
        """Is there a hand in the arm's reach?"""
        hands = [np.argwhere(m).mean(0) - BASE for name in HAND for s, m in self.all(name) if s > SURE and (m & self.inside).any()]
        return any(self.held is None or np.linalg.norm(at - self.eye.place(self.eye.pixel(self.held), HIGH)) > 60 for at in hands)

    def reached(self, im):
        """The same in a newer picture, for another thread: what the last look has found stays as it is."""
        now = copy.copy(self)
        now.asked = HAND
        now.see(im)
        return now.reaching()

    def glance(self, im, eye):
        """Once a second while the arm is idle: looks as soon as the desk is quiet, so that the next job can begin at once."""
        if self.before is not None and not changes(self.before, im, eye.reach()):
            self.look(im, eye)
        self.before = im

    def all(self, name):
        """[(how sure, outline)] of what that name fits, the surest first."""
        self.asked = {*self.asked, name}
        if name not in self.known:
            self.ask([name])
        return self.known[name]

    def anything(self):
        """The outlines of all things, also of what SAM 3 has no word for, white on white say: that is neither desk nor paper nor arm."""
        found = [m for _, m in self.all(*ANY)]
        rest = self.inside & self.shown & (np.hypot(self.x, self.y) > 110) & ~self.cover((*DESK, *PAPER), SURE) & ~self.cover(ITSELF, HARDLY)
        _, parts, sizes, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8(rest), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)))
        more = [parts == i for i in np.flatnonzero(sizes[1:, cv2.CC_STAT_AREA] > 200) + 1]
        return found + [m for m in more if not any((m & o).any() for o in found)]

    def cover(self, names, sure):
        """Everything that any of those names fits."""
        return np.any([np.zeros(SHAPE, bool), *[m for name in names for s, m in self.all(name) if s > sure]], axis=0)

    def size(self, name):
        return self.met.get(name, {}).get("size")

    def looks(self, mask, im=None):
        """What is there, by its looks: how much of it has which colour, and how large it is (mm2). im: the picture that the outline is in, if that isn't the map."""
        lab = np.clip(cv2.cvtColor(cv2.remap(self.im, self.map, None, cv2.INTER_LINEAR) if im is None else im, cv2.COLOR_BGR2LAB)[mask], (0, 64, 64), (255, 191, 191))  # strong colours count too
        share = np.histogramdd(lab, bins=(3, 8, 8), range=((0, 256), (64, 192), (64, 192)))[0].ravel() / mask.sum()
        return dict(colours={int(i): round(share[i], 3) for i in np.flatnonzero(share > .01)}, area=int(mask.sum()))

    def like(self, name, mask):
        """How much what is there looks like that thing, if it has met it (0 to 1)."""
        was, now = getattr(name, "looks", None) or self.met.get(name, {}).get("looks"), self.looks(mask)
        return was and min(1, 1.5 * min(now["area"] / was["area"], was["area"] / now["area"])) * sum(min(v, now["colours"].get(int(i), 0)) for i, v in was["colours"].items()) or 0

    def coloured(self, name, mask, im=None, now=None):
        """How well its colours are those of that thing, also in other light (0 to 1). An eraser as it was at noon: .6 by a lamp, .3 for the wrist's camera, and
        .04 for what is white or teal. now: its looks, if they are known already."""
        def soft(colours):
            share = np.zeros(192)
            share[[int(i) for i in colours]] = [*colours.values()]
            blurred = cv2.GaussianBlur(np.moveaxis(share.reshape(3, 8, 8), 0, 2), (5, 5), 1, borderType=cv2.BORDER_CONSTANT) @ (np.eye(3) + np.eye(3, k=1) / 2 + np.eye(3, k=-1) / 2)
            return blurred / np.linalg.norm(blurred)
        was = getattr(name, "looks", None) or self.met.get(name, {}).get("looks")
        return float((soft(was["colours"]) * soft((now or self.looks(mask, im))["colours"])).sum()) if was else 1

    def its(self, name, mask, im, sides=None):
        """Are those the colours of that thing, and not rather those of another one that it has met? sides: how long and wide it is, for then only another one of about that size counts."""
        now = self.looks(mask, im)
        mine = self.coloured(name, mask, im, now)
        return mine > .6 or mine > .2 and all(self.coloured(other, mask, im, now) < mine + .2 for other, known in self.met.items() if known.get("looks") and other != name and self.as_large(other, sides))  # a white side in the shade is as grey as a compass

    def as_large(self, other, sides):
        """Could something with those sides (mm) be that thing, by its size? Always, as long as it doesn't know them. A thing that it has never measured is no rival then."""
        size, sides = sorted(self.size(other) or []), sorted(sides or [])
        return len(sides) < 2 or len(size) == 3 and abs(size[2] - sides[-1]) < 12 and abs(size[1] - sides[-2]) < 8

    def fits(self, name, mask):
        """Not if its colours are other ones: "eraser" fits many a small thing. Nor if it looks different and the finder knows only a word that stands in for the name."""
        mine = self.coloured(name, mask)
        if mine < .5 and any(known.get("looks") and self.coloured(other, mask) > mine + .5 for other, known in self.met.items()):  # a white domino is .3 of an eraser, and all of a box
            return False
        return mine > .2 and (not self.met.get(name, {}).get("word") or self.like(name, mask) > .1)

    def recognised(self, name):
        """The outline of a thing that it has met, recognised by its looks alone: words don't always work. If called() has found one that does, that decides."""
        one = hasattr(name, "spot")  # memory.py knows how that very one looks
        if self.met.get(name, {}).get("word") and not one:
            return []
        like = sorted([(self.like(name, m), m) for s, m in self.all(*ANY)], key=lambda t: -t[0])[:2]
        return [m for same, m in like[:1] if same > (.3 if one else .5) and (len(like) < 2 or same > 1.6 * like[1][0])]

    def there(self):
        """All that lies there, for somebody who can't see it: [(the names it goes by, its size, colour and pixel in words)]."""
        own, colours, out = self.cover(ITSELF, SURE), cv2.remap(self.im, self.map, None, cv2.INTER_LINEAR), []
        for m in self.anything():
            if (m & own).sum() < .3 * m.sum():
                names = [name for name in self.met if any(sure > SURE and (m & o).sum() > .5 * (m | o).sum() for sure, o in self.all(name)) and self.fits(name, m)]
                it, (b, g, r) = Thing(m, max(0, LOW * np.percentile(self.high[m], 80)), self.eye.at), np.median(colours[m], axis=0).astype(int)
                wide, long = sorted(cv2.minAreaRect(np.argwhere(it.foot).astype(np.float32))[1])
                out.append((names, f"{long:.0f} x {wide:.0f} mm, {it.high:.0f} high, #{r:02x}{g:02x}{b:02x}, at the pixel {self.pixel(it.at)}"))
        return out

    def called(self, name, pixel):
        """That name is for the thing at that pixel from now on. It knows it by its looks then, and by a plain word if one fits it and nothing else here."""
        at, fits = cell(*self.eye.place(pixel, HIGH)), {}
        off, _, it = min(((np.linalg.norm(np.argwhere(m) - at, axis=1).min(), m.sum(), m) for m in self.anything()), key=lambda t: t[:2], default=(np.inf, 0, None))
        if off > 10:  # mm. The middle of a ring isn't on it
            raise Refused(f"there is no thing at the pixel {tuple(pixel)}")
        for words in batched(PLAIN, 4):  # see see()
            self.ask(words)
        for word in PLAIN:
            found = [(sure, m) for sure, m in self.all(word) if sure > SURE]
            if len(found) == 1 and (found[0][1] & it).sum() > .7 * (found[0][1] | it).sum():
                fits[word] = found[0][0]
        self.met.setdefault(name, dict(note="", size=None)).update(looks=self.looks(it), word=max(fits, key=fits.get, default=None))
        self.known.pop(name, None)
        self.pointed[name] = it

    def thing(self, mask, sides):
        """What has that outline. sides: its three, if they are known."""
        ways = [Thing(mask, side, self.eye.at, True) for side in sides or ()]  # it may lie, or stand on one end
        return min(ways, key=lambda t: t.misfit(sides)) if sides else Thing(mask, LOW * np.percentile(self.high[mask], 80), self.eye.at)

    def things(self, name):
        """All things of that name in reach."""
        found, sides = [], self.size(name)
        best = max([s for s, m in self.all(name)], default=0)
        masks = [m for s, m in self.all(name) if s > max(SURE, best - .25)] or self.recognised(name)  # not what it is much less sure of
        masks = [m for m in masks if self.fits(name, m)]
        masks += self.recognised(name) * hasattr(name, "spot")  # memory.py knows how that very one looks
        was = None if hasattr(name, "spot") else self.pointed.get(name)
        if was is not None and not any((m & was).any() for m in masks):  # it only looks different, in the arm's shadow or
            masks += [m for m in self.anything() if (m & was).sum() > .6 * (m | was).sum()][:1]  # on white paper: what still lies there is that one
        if len(masks) > 1 and self.met.get(name, {}).get("looks"):  # not what is more like another thing that it has met
            others = [other for other in self.met if {*other.split()} & {*name.split()} not in ({*other.split()}, {*name.split()}) and self.as_large(other, sides)]  # a "blue pen" is a pen too
            masks = [m for m in masks if max([self.like(other, m) for other in others], default=0) < max(.3, self.like(name, m))]
        if len(masks) == 1 and best > .7 and self.coloured(name, masks[0]) > .6:  # or bit by bit it would take another thing for this one
            self.met.setdefault(name, dict(note="", size=None))["looks"] = self.looks(masks[0])
        for m in masks:
            if any((m & t.seen).sum() > .6 * min(m.sum(), t.seen.sum()) for t in found):  # only a part of that one
                continue
            found.append(next((t for t in self.wide or () if (t.seen & m).sum() > .8 * m.sum()), None) or self.thing(m, sides))
        return [t for t in found if self.inside[cell(*t.at)]]

    def line(self, mask):
        """That outline in pixels, for the page."""
        edge = max(cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        return [self.map[j, i] for i, j in cv2.approxPolyDP(edge, 1.5, True)[:, 0]]

    def pixel(self, at):
        """The one that shows that place (mm)."""
        return tuple(int(v) for v in self.eye.pixel([*at, level(self.eye.desk, *at) + HIGH]))

    def find(self, name, at=None, pile=False):
        """That thing, or the place that a pixel shows. at: the pixel it is near, for when there are several. pile: several on top of each other are one, to put
        something on."""
        if not isinstance(name, str):
            x, y = self.eye.place(name, HIGH)
            return Thing(np.hypot(self.x - x, self.y - y) < 10, 0, self.eye.at)
        found = self.things(name)
        if hasattr(name, "spot"):  # one that memory.py follows: that very one, so only where it has to be
            if name.spot is None or name.lost:
                raise Refused(f"the {name} isn't where it was last")
            found = [t for t in found if (t.seen & grow(name.spot, WRONG)).sum() > .5 * t.seen.sum()] or [self.thing(name.spot, self.size(name))]  # nothing has changed there
            return min(found, key=lambda t: np.linalg.norm(t.at - np.argwhere(name.spot).mean(0) + BASE))
        if not found:
            there = "; ".join(f"{' or '.join(names) or 'something'}, {how}" for names, how in self.there())
            raise Refused(f"I can't see any {name} within reach. This lies there: {there or 'nothing'}")
        if pile and at is None and max(np.linalg.norm(t.at - found[0].at) for t in found) > 0 and all(np.linalg.norm(t.at - found[0].at) < 40 for t in found):
            pile = np.any([t.seen for t in found], 0)
            if (high := LOW * np.percentile(self.high[pile], 80)) > 1.4 * min(t.high for t in found):
                whole = Thing(pile, high, self.eye.at, True)
                whole.layers = [t.seen for t in found]
                return whole
        if len(found) > 1 and at is None:
            raise Refused(f"there are {len(found)} things that could be the {name}, around the pixels {', '.join(str(self.pixel(t.at)) for t in found)}: take() and put() can be told "
                          "which, with `at`")
        return min(found, key=lambda t: 0 if at is None else np.linalg.norm(t.at - self.eye.place(at, HIGH)))

    def near(self, im):
        """How near things look to the depth network, in units of its own, for each place of the map."""
        if self.sim:
            return cv2.remap(self.sim.near(), self.map, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)  # nothing is endlessly far at its edge
        rgb = (cv2.resize(im, (924, 518))[..., ::-1] / 255 - [.485, .456, .406]) / [.229, .224, .225]
        with torch.inference_mode():
            near = self.depth(torch.tensor(rgb.transpose(2, 0, 1)[None]).to("cuda", torch.float16)).predicted_depth[0].float().cpu().numpy()
        return cv2.remap(cv2.resize(near, im.shape[1::-1]), self.map, None, cv2.INTER_LINEAR)

    def heights(self, near):
        """How high what the camera sees there is (mm over the desk). The bare desk tells how to read the network, which also takes it for a little bent.
        If the network doesn't even see how that slopes away, it hasn't understood the picture, and everything counts as flat."""
        desk, x, y = self.bare & self.inside, self.x / 300, self.y / 300
        if np.corrcoef(near[desk], 1 / self.ahead[desk])[0, 1] < .7:
            return np.zeros(SHAPE)
        high = (1 if self.sim else READS) * self.eye.at[2] * (1 - 1 / self.ahead / np.polyval(np.polyfit(near[desk], 1 / self.ahead[desk], 1), near))
        bend = np.stack([x ** 0, x, y, x * x, x * y, y * y], -1)
        return high - bend @ np.linalg.lstsq(bend[desk][::7], high[desk][::7], rcond=None)[0]

    def tops(self, *but):
        """The map from above: how tall what stands in each place is (mm), without those things, the arm itself and all that is flat."""
        high = self.high.copy()
        no = [t.seen for t in but]
        if self.held is not None:  # nor what it holds, which looks larger up there
            x, y = self.eye.place(self.eye.pixel(self.held), HIGH)
            no += [m for s, m in self.all(*ANY) if np.hypot(self.x - x, self.y - y)[m].min() < 40 * self.eye.at[2] / (self.eye.at[2] - self.held[2])]
        high[grow(self.cover(ITSELF, SURE), 25) | (high < FLAT) | np.any([np.zeros(SHAPE, bool), *[grow(m, 12) for m in no]], 0)] = 0  # 25: the wrist's cable
        if self.tip is not None and self.tip[2] > 150:  # nothing on the desk is as tall as the hand, where the hand is: that hangs in it, or on it
            x, y = self.eye.place(self.eye.pixel(self.tip), HIGH)
            high[(np.hypot(self.x - x, self.y - y) < 100 * self.eye.at[2] / (self.eye.at[2] - self.tip[2])) & (high > self.tip[2] - 80)] = 0
        i, j = np.nonzero(high)
        up, out = high[i, j], np.zeros(SHAPE, np.float32)
        x, y = [v + (c - v) * up / self.eye.at[2] for v, c in zip((self.x[i, j], self.y[i, j]), self.eye.at)]  # the camera sees a top further back than it is
        np.maximum.at(out, cell(x, y), up)
        return out
