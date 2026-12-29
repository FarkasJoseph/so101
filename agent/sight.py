"""What is on the desk, from one picture. SAM 3 outlines whatever a word means, and Depth Anything sees how tall things are. All of it lands on a map
of the desk seen from above, a pixel for each mm. Nothing in here knows any thing by heart: it outlines all that lies there without a name, and each outline is
called what the things that it has met before look like there, or nothing if it is new. It gathers those examples by itself: see Looks.

It needs vla/'s environment and an Nvidia card with 3 GB to spare. The first time it downloads SAM 3's small text half (2 GB,
https://huggingface.co/vil-uob/sam3-litetext-s0) and https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (100 MB).
"""
import copy
import threading
import time
from contextlib import contextmanager, suppress
from itertools import batched

import cv2
import numpy as np
import torch
from transformers import AutoModel, AutoModelForDepthEstimation, AutoProcessor

from eyes import REACH, changes, level
from hands import Refused, along
from record import OPEN

SAM, DEPTH = "vil-uob/sam3-litetext-s0", "depth-anything/Depth-Anything-V2-Small-hf"
SURE, HARDLY = .5, .2  # of 1: how sure it has to be of a thing that was asked for, and of one that is only in the way
DESK, ANY, PAPER, HAND, ITSELF = ("desk", "surface"), ("object",), ("piece of paper",), ("hand",), ("robot arm",)  # what it calls these
SHAPE, BASE = (360, 640), np.array([20, 320])  # the map's size, mm ahead and across, and where the arm's base is on it
ITEM = "item"  # for this one SAM 3 outlines every single thing there is, as long as it isn't asked whether there is any
HIGH = 6  # mm over the desk: the map is right for things about that high
READS = .65  # of the heights that the network sees are true, on the arm itself
LOW = .8  # and to take a thing it goes by that much of its height: too low does little harm, and too high makes it miss
FLAT = 30  # mm: the arm needn't mind what is lower
QUICK = 672  # pixels: things look so large to the wrist's camera that this does, and it takes 0.2 s where SAM 3's own 1008 takes 0.5
WRONG = 20  # mm at most between where a thing is and where it was thought to be
WORDS = {*DESK, *ANY, *PAPER, *HAND, *ITSELF}  # what these mean SAM 3 has to know, all else is a thing
ITEMS = .35  # of 1: how sure it has to be of an outline
# How much speaks for a name counts as the log of the odds against something new: 0 is as good as new, and 3 is 20 to 1
NEW, SPREAD = .66, .035  # of 1: how alike two looks at one thing are at least, as a rule, and how much more alike is one more of that
OFF, MOST = 6, 15  # mm: the same for how far its size is off, and from where on more doesn't count: something can hide a part of it
LEARNS, KNOWN = .9, 5  # how sure it has to be of a thing to learn what it looks like, and from how much on it knows that look already
EXAMPLES = 60  # of each thing at most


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


class Looks:
    """What the things that it has met look like: some examples of each, from all sides, near and far, by daylight and in the arm's shadow. An example is what SAM 3
    makes of the picture anyway, on average inside the outline: 1024 numbers, of length 1. All things compete for each outline, and something new can win too."""

    def __init__(self, file=None):
        self.file, self.of = file, {}  # {name: its examples, one below the other}
        if file and file.exists():
            with np.load(file) as f:
                self.of = {name: f[name] for name in f.files}

    def like(self, prints):
        """{name: how alike each of those is to that thing}, 0 where it is as if it was new. By the three examples that are nearest."""
        return {name: (np.sort(prints @ known.T, 1)[:, -3:].mean(1) - NEW) / SPREAD for name, known in self.of.items()}

    def tell(self, name, look):
        """Somebody says that this is what it looks like: then nothing else does."""
        for other, known in self.of.items():
            if not kin(name, other):
                self.of[other] = known[(known @ look - NEW) / SPREAD < KNOWN]
        self.of = {other: known for other, known in self.of.items() if len(known)}
        self.add(name, look)

    def add(self, name, look):
        """One more example. If there are too many, the one goes that is most like another."""
        known = np.vstack([self.of.get(name, np.zeros((0, len(look)), np.float32)), look]).astype(np.float32)
        if len(known) > EXAMPLES:
            known = np.delete(known, np.unravel_index((known @ known.T - 2 * np.eye(len(known))).argmax(), (len(known),) * 2)[0], 0)
        self.of[name] = known
        if self.file:
            with open(new := self.file.with_suffix(".new"), "wb") as f:
                np.savez(f, **self.of)
            with suppress(PermissionError):  # another program is reading it just now. The next one takes this along
                new.replace(self.file)


def kin(a, b):
    """Do those names mean the same thing? A "blue pen" is a pen too."""
    return a is not None and b is not None and ({*a.split()} <= {*b.split()} or {*b.split()} <= {*a.split()})


def edge(m):
    """The edge of an outline (pixels), of its largest part if it is in several."""
    return max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]


def alike(a, b):
    """How much of all that either of the two outlines covers is in both. Every fourth pixel tells."""
    a, b = a[::4, ::4], b[::4, ::4]
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def lying(at, sides, turn, high):
    """How a rectangle lies on the desk, in numbers, as Thing.outline() says it."""
    return {k: round(float(v)) for k, v in dict(x=at[0], y=at[1], long=sides[0], wide=sides[1], high=high, turn=(turn + 90) % 180 - 90).items()}


def times(n, x):
    """The same n times over, for n words that are asked for at once."""
    return x.expand(n, *x.shape[1:]) if hasattr(x, "expand") else tuple(times(n, y) for y in x)


class Sight:
    asked = ()  # the names that somebody has asked for since the last picture came in
    known = {}  # what all() has found in it, by name
    single, spoken = None, {}  # what every() has found in it, and what SAM 3 has for each word that it was asked

    def __init__(self, sim=None):
        """sim: a simulated desk, table.py's. Its plain pictures mean nothing to the depth network, but it knows how near things are."""
        self.sim = sim
        self.words = AutoProcessor.from_pretrained(SAM)
        self.sam = AutoModel.from_pretrained(SAM, dtype=torch.float16, device_map="cuda").eval()  # straight there: the PC has little memory to spare
        less, n = copy.deepcopy(self.sam.config), QUICK // 14
        less.vision_config.backbone_config.image_size, less.vision_config.backbone_feature_sizes = QUICK, [[4 * n] * 2, [2 * n] * 2, [n] * 2]
        self.quick = AutoProcessor.from_pretrained(SAM), AutoModel.from_pretrained(SAM, config=less, dtype=torch.float16, device_map="cuda").eval()
        self.quick[0].image_processor.size = dict(height=QUICK, width=QUICK)
        self.quick[1].load_state_dict(self.sam.state_dict(), assign=True)  # the same weights, not a second time
        self.read = None, None  # the picture that it has read last, and what came of it
        self.again = None, None, None, None  # the last picture of other(), and what all() and every() have found in that so far
        self.words_used = set()  # the names that somebody has asked for since it began
        self.depth = sim or AutoModelForDepthEstimation.from_pretrained(DEPTH, dtype=torch.float16, device_map="cuda").eval()
        self.x, self.y = np.mgrid[:SHAPE[0], :SHAPE[1]] - BASE[:, None, None]
        self.inside = (np.hypot(self.x, self.y) < REACH) & (self.x > 0)
        self.im, self.before = None, None  # the picture that it knows all about, and the one from a second ago
        self.looking = threading.Lock()  # one look at a time
        self.held = None  # where the arm has hold of something (mm): that can look like a hand
        self.tip = None  # where its fingertips were at the last look (mm)
        self.pointed = {}  # {name: outline}: what called() was shown, and where the arm has put things
        self.wide = None  # the things that wider() has found, until the next look
        self.met = {}  # {name: dict(note, size: its three sides (mm), word: what the finder knows it by, grips)}, of the things it knows something about
        self.album = Looks()  # and what they look like
        self.lie = []  # what lies where, whatever it is, and all that has spoken for one name or another while it lay there: see named()

    def wake(self):
        """For the seconds before a look: after a second or two of rest the graphics card runs slower, and a look takes up to twice as long. So this keeps it busy until the look begins."""
        def busy():
            x, until = torch.rand(2048, 2048, device="cuda", dtype=torch.float16), time.monotonic() + 1.5
            with torch.inference_mode():
                while time.monotonic() < until and not self.looking.locked() and self.im is not None:  # look() has none until it is through
                    (x @ x).sum().item()
        if torch.cuda.is_available():
            threading.Thread(target=busy, daemon=True).start()

    def look(self, im, eye):
        """Takes a new picture in, unless nothing has changed on the desk. Returns whether it did."""
        if self.im is not None and self.wide is None and eye is self.eye and not changes(self.im, im, eye.reach()) and self.steady(im):
            return False
        self.im, self.wide = None, None  # no picture, until it is through with this one
        self.asked = {*self.asked, *[name for name, found in self.known.items() if found and min(self.size(name) or [0]) > FLAT]}  # it has to know where that is now
        self.through(eye)
        self.see(im)
        things = np.any([self.cover(ANY, HARDLY), *[o["seen"] for o in self.every()]], 0)
        self.bare = cv2.morphologyEx(np.uint8(self.cover(DESK, SURE) & ~things), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0  # without specks
        self.paper, self.hand = self.cover(PAPER, SURE), self.reaching()
        self.high = self.heights(self.near(im))
        for o in self.every():  # the camera sees right through a clear cup
            if o["name"] and o["sure"] > SURE and self.size(o["name"]):
                self.high[o["seen"]] = np.maximum(self.high[o["seen"]], min(self.size(o["name"])))
        self.im, self.again = im, (im, self.known, self.single, self.spoken)  # all_round() mostly asks about the same picture next
        return True

    def steady(self, im):
        """Is the desk as bright as in the last picture, everywhere? changes() doesn't mind that, but then a dark thing on a dark desk could come and go."""
        off = cv2.absdiff(cv2.blur(self.im, (9, 9)), cv2.blur(im, (9, 9))).max(2)
        return (off * self.eye.reach()).max() < 35

    def through(self, eye):
        """From now on pictures are from there."""
        if not hasattr(eye, "maps"):  # one look comes here several times
            x, y = self.x.ravel(), self.y.ravel()
            places = np.c_[x, y, level(eye.desk, x, y) + HIGH]
            ahead = ((places - eye.at) @ eye.R[:, 2]).reshape(SHAPE)
            onto = np.float32(np.where(ahead[..., None] > 20, eye.pixel(places).reshape(*SHAPE, 2), -1))  # what is behind it is in no picture
            eye.maps = ahead, onto, (onto > 0).all(2) & (onto < eye.size).all(2)
        self.eye, (self.ahead, self.map, self.shown) = eye, eye.maps

    @contextmanager
    def other(self, im, eye, *names):
        """For a while all() and find() go by another picture than the last look()'s, from there. The rest stays as it was. names: what will be asked for in it."""
        with self.looking:
            before = self.eye, self.ahead, self.map, self.shown, self.seen, self.known, self.single, self.spoken, self.asked, self.words, self.sam
            try:
                if eye.bent:  # the wrist's
                    self.words, self.sam = self.quick
                if eye is not self.eye:
                    self.through(eye)
                self.asked = names
                self.see(im)
                if self.again[0] is im:  # the arm looks at the same picture several times, for one thing after another
                    self.known, self.single, self.spoken = self.known | self.again[1], self.again[2], self.again[3]
                yield
            finally:
                self.again = im, self.known, self.single, self.spoken
                self.eye, self.ahead, self.map, self.shown, self.seen, self.known, self.single, self.spoken, self.asked, self.words, self.sam = before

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
        size, soft = sorted(self.size(name) or [max(HIGH, high)]), bool(self.met.get(name, {}).get("soft"))
        with self.other(im, eye, name):
            every = [(o, self.footprint(o["line"], size[0])) for o in self.every(name)]
        mine = [(o, box) for o, box in every if kin(o["name"], name) and np.hypot(*box[0]) > 70]  # nearer is the arm's own foot
        out = []
        for o, ((x, y), (long, wide), turn) in mine:
            fits = len(size) < 3 or -12 < long - size[2] < 7 and -6 < wide - size[1] < 5  # round edges get lost
            beside = [dict(x=round(u), y=round(v), long=round(a), wide=round(b), high=size[0], turn=round(t)) for other, ((u, v), (a, b), t) in every
                      if not kin(other["name"], name) and np.hypot(u - x, v - y) < 60 + a / 2]
            touched = any(cv2.rotatedRectangleIntersection(*[(at, (a + 5, b + 5), t) for at, (a, b), t in (box, ((x, y), (long, wide), turn))])[0] for other, box in mine if other is not o)
            out.append(lying((x, y), (long, wide), turn, size[0]) | dict(same=180, whole=o["whole"], fits=fits, soft=soft, beside=beside, alone=not touched, sure=round(float(o["sure"]), 2)))
        return sorted(out, key=lambda o: np.hypot(o["x"], o["y"]))

    def all_round(self, im, eye):
        """Every separate thing in a picture from either camera, the nearest to the arm first, as round() says how it lies. name: what it is, or None if that is
        something new. sure: how sure that is (0 to 1). whole: whether it is all in the picture. outline: its edge in there (pixels)."""
        with self.other(im, eye):
            every = [o for o in self.every() if np.hypot(*o["place"][0]) > 70 or o["sure"] > .9]  # nearer is the arm's own foot, and it is never that sure what that is
        return sorted([lying(*o["place"], o["high"]) | dict(name=o["name"], size=self.size(o["name"]), sure=round(float(o["sure"]), 2), whole=o["whole"], soft=bool(self.met.get(o["name"], {}).get("soft")), outline=cv2.approxPolyDP(o["line"], 1.5, True)[:, 0].tolist())
                       for o in every], key=lambda o: np.hypot(o["x"], o["y"]))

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

    def bare_now(self, places):
        """The same for the last look(), by its map. That ends 34 cm ahead of the arm: further out the picture itself has to say it."""
        beyond = [p[0] + BASE[0] >= SHAPE[0] for p in places]
        there = iter(self.bare_at(self.im, self.eye, [p for p, far in zip(places, beyond) if far]) if any(beyond) else [])
        return [next(there) if far else bool(self.bare[cell(*p)]) for p, far in zip(places, beyond)]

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
        self.known, self.single, self.spoken = {}, None, {}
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
            out.presence_logits[[name == ITEM for name in names]] = 20  # it isn't asked whether there is any: too often it doubts that
        return [[(float(s), m.cpu().numpy().astype(np.uint8)) for s, m in zip(got["scores"], got["masks"])]
                for got in self.words.post_process_instance_segmentation(out, threshold=HARDLY, mask_threshold=.5, target_sizes=[self.eye.size[::-1]] * len(names))]

    def ask(self, names):
        """Finds what each of those names fits, for all(): a thing among every(), and what isn't one, like the desk, by SAM 3's word for it."""
        words = [name for name in names if name in WORDS]
        for name, got in zip(words, self.fits_in(words) if words else ()):
            self.known[name] = sorted([(s, seen) for s, m in got if ((seen := self.mapped(m)) & self.inside).sum() > 60], key=lambda t: -t[0])
        for name in {*names} - {*words}:
            self.known[name] = sorted([(o["sure"], o["seen"]) for o in self.every(name) if kin(o["name"], name) and (o["seen"] & self.inside).sum() > 60], key=lambda t: -t[0])

    def mapped(self, m):
        """An outline in the picture, on the map."""
        return cv2.remap(m, self.map, None, cv2.INTER_NEAREST) > 0

    def every(self, *names):
        """All separate things in the picture that all() goes by, as dicts: outline (in there), seen (on the map), look, whole, place (its rectangle on the desk), high, name
        and sure. names: what somebody asks for. It has to know what a thing looks like, or SAM 3 what the word means."""
        self.words_used |= {*names}
        few = [name for name in sorted(self.words_used) if len(self.album.of.get(name, ())) < 3]  # there SAM 3's idea of the word helps, but each four of them take .2 s
        if self.single is None or any(name not in self.spoken for name in few):
            self.spoken = {name: got for some in batched([ITEM, *ITSELF, *few], 4) for name, got in zip(some, self.fits_in(some))}
            before = self.lie
            self.single = self.named(self.apart())
            for cup in [o for o in self.single if o["name"] and not OPEN.isdisjoint(o["name"].split())]:  # what one sees through it, or in it, is a thing too, if it knows that one
                now, self.lie = self.lie, before
                inside = [o for o in self.named(self.apart(cup["outline"])) if o["name"] and o["sure"] > SURE and not kin(o["name"], cup["name"])]
                self.single, self.lie = self.single + inside, now + inside
        return self.single

    def apart(self, within=None):
        """The outlines in the picture of all that lies there, each thing on its own: neither the arm, nor a part of a thing, nor several at once. within: only what is in that outline."""
        self.own = own = np.any([np.zeros(self.eye.size[::-1], bool), *[m > 0 for s, m in self.spoken[ITSELF[0]] if s > SURE]], 0)
        found = [(s, m) for s, m in self.spoken[ITEM] if s > HARDLY] + [(s, m) for name, got in self.spoken.items() if name not in (ITEM, *ITSELF) for s, m in got if s > SURE]
        many = cv2.countNonZero  # .sum() takes ten times as long
        found = sorted([(s, m) for s, m in found if 200 < (n := many(m)) < m.size / 8 and many(m & own) < .5 * n
                        and np.hypot(*self.eye.place([(c := cv2.moments(m, True))["m10"] / n, c["m01"] / n], HIGH)) < 2 * REACH
                        and (within is None or (m & within).sum() > .75 * m.sum() and m.sum() < .5 * within.sum())], key=lambda t: -t[0])
        if not found:
            return []
        flat = np.float32([m[::4, ::4].ravel() for _, m in found])
        both, size, kept = flat @ flat.T, flat.sum(1) + 1, []
        lines = [edge(m) for _, m in found]
        heaps = [self.heap(i, lines, both, size, flat) for i in range(len(found))]
        for i in [i for i, (s, _) in enumerate(found) if not heaps[i] and (s > ITEMS or any(i in parts for parts in heaps))]:
            inside = [k for k in kept if both[i, k] > .75 * size[k]]
            if any(both[i, k] > .6 * (size[i] + size[k] - both[i, k]) or both[i, k] > .75 * size[i] for k in kept) or len(inside) > 1 and both[i, inside].sum() > .6 * size[i]:
                continue  # that one again, or a part of it, or a heap of them
            kept = [k for k in kept if k not in inside] + [i]
        return [found[k][1] for k in kept]

    def heap(self, i, lines, both, size, flat):
        """If outline i is too large for any one thing, but mostly made of others that are things of one kind that it knows, some of them partly hidden: which others. SAM 3 is surer of a fallen row of
        dominoes than of each of them."""
        inside = [k for k in range(len(lines)) if both[i, k] > .75 * size[k] and size[k] < .6 * size[i]]
        for name in [name for name in self.met if len(self.size(name) or ()) == 3] if len(inside) > 1 else ():
            _, wide, long = sorted(self.size(name))
            sides = {k: sorted(self.footprint(lines[k], HIGH)[1]) for k in inside}
            parts = [k for k, (a, b) in sides.items() if a < wide + OFF and b < long + OFF and a * b > .25 * wide * long]
            if len(parts) > 1 and self.sized(lines[i], name) < 0 < max(self.sized(lines[k], name) for k in parts) and flat[parts].max(0) @ flat[i] > .6 * size[i]:
                return parts
        return []

    def prints(self, outlines):
        """What SAM 3 makes of the picture inside each of those outlines: a row of length 1 for each, as Looks has them."""
        seen = self.seen.last_hidden_state[0].float()
        n = int(len(seen) ** .5)
        inside = np.stack([cv2.resize(np.float32(m), (n, n), interpolation=cv2.INTER_AREA).ravel() for m in outlines])
        looks = torch.tensor(np.where(inside > .5, inside, .01 * inside) + 1e-6, device=seen.device, dtype=seen.dtype) @ seen
        return torch.nn.functional.normalize(looks).cpu().numpy()

    def named(self, outlines):
        """What each of those is, see every(): by how it looks, how large it is, what SAM 3 calls it, and what spoke for it when it was seen from elsewhere, for as long as
        it lies there. All things that it has met compete for it, and so does something new."""
        if not outlines:
            return []
        looks, every, view = self.prints(outlines), [], tuple(self.eye.at // 40)
        like, beside = self.album.like(looks), cv2.dilate(np.uint8(self.own), np.ones((9, 9), np.uint8)) > 0
        for i, m in enumerate(outlines):
            line, seen, says = edge(m), self.mapped(m), {}
            whole = bool(line.min() > 8 and (line.max(0) < np.array(self.eye.size) - 9).all() and beside[line[:, 1], line[:, 0]].mean() < .05)  # else a finger may hide a part of it
            for name in {*like, *self.spoken} - {ITEM, *ITSELF}:
                says[name] = np.clip(like[name][i], -6, 6) if name in like else -1
                if says[name] > -4:  # else nothing helps
                    called = max([s for s, o in self.spoken.get(name, ()) if s > .5 and alike(o, m) > .5], default=.5)
                    told = name in self.pointed and alike(self.pointed[name], seen) > .6  # it only looks different, on white paper say
                    says[name] += 10 * (called - .5) + 3 * told + whole * self.sized(line, name)
            every.append(dict(outline=m, line=line, seen=seen, look=looks[i], whole=whole, at=np.array(self.footprint(line, HIGH)[0]), views={view: says}))
        near, was = sorted((np.linalg.norm(o["at"] - w["at"]), i, k) for i, o in enumerate(every) for k, w in enumerate(self.lie)), {}
        for far, i, k in near:
            if far < WRONG and i not in was and k not in was.values() and every[i]["look"] @ self.lie[k]["look"] > NEW:
                was[i] = k
                every[i]["views"] = dict([*{v: says for v, says in self.lie[k]["views"].items() if v != view}.items()][-3:]) | every[i]["views"]
        for o in every:
            self.settle(o)
            size = self.size(o["name"])
            o["high"] = min(size) if size else HIGH if self.im is None else max(HIGH, LOW * np.percentile(self.high[o["seen"]], 80)) if o["seen"].any() else HIGH
            o["place"] = self.footprint(o["line"], o["high"])
        gone = [k for k, w in enumerate(self.lie) if k not in was.values() and not self.sees(w["at"])]  # nobody knows
        self.lie = every + [self.lie[k] for k in gone]
        return every

    def sees(self, at):
        """Does it see that place well in this picture?"""
        u, v = self.eye.pixel([*at, level(self.eye.desk, *at) + HIGH])
        return 60 < u < self.eye.size[0] - 60 and 60 < v < self.eye.size[1] - 60

    def settle(self, o):
        """Sums up what speaks for which name. And if it is sure of a thing though that looks new, and not by its looks alone, it learns that look."""
        *before, now = o["views"].values()
        speaks = {name: now.get(name, 0) + sum(says.get(name, 0) for says in before) / 2 for says in o["views"].values() for name in says}
        odds = {name: np.exp(min(v, 30)) for name, v in speaks.items()}
        best = max(odds, key=odds.get, default=None)
        if best is None or odds[best] < 1:
            o["name"], o["sure"] = None, 1 / (1 + sum(odds.values()))
            return
        o["name"], o["sure"] = best, odds[best] / (1 + odds[best] + sum(v for name, v in odds.items() if not kin(name, best)))
        looks = self.album.like(o["look"][None]).get(best, [-1])[0]
        if o["sure"] > LEARNS and o["whole"] and looks < KNOWN and speaks[best] > max(looks, -6) and best in self.met:
            self.album.add(best, o["look"])

    def sized(self, line, name):
        """How well the outline with that edge fits the sides of that thing, whichever of them is up: how much that speaks for it."""
        sides = sorted(self.size(name) or ())
        off = [np.abs(np.subtract(sorted(self.footprint(line, high)[1]), sides[:up] + sides[up + 1:])).sum() for up, high in enumerate(sides)] if len(sides) == 3 else [OFF]
        return 1 - min(*off, MOST) / OFF

    def footprint(self, line, high):
        """The rectangle that something with that edge in the picture covers on the desk, if it is that high: its middle, how long and wide it is (mm), and its turn (deg)."""
        top, foot = [cv2.convexHull(np.float32(self.eye.place(line[::len(line) // 60 + 1], z))) for z in (high, 0)]
        shared, both = cv2.intersectConvexConvex(top, foot)  # its sides stick out towards the camera in one, and away from it in the other
        at, (long, wide), turn = cv2.minAreaRect(both if shared > 60 else top)
        return at, (max(long, wide), min(long, wide)), turn + 90 * (long < wide)

    def reaching(self):
        """Is there a hand in the arm's reach?"""
        hands = [np.argwhere(m).mean(0) - BASE for name in HAND for s, m in self.all(name) if s > SURE and (m & self.inside).sum() > 300]  # mm2: a pink eraser's end at the picture's edge passed for one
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

    def cover(self, names, sure):
        """Everything that any of those names fits."""
        return np.any([np.zeros(SHAPE, bool), *[m for name in names for s, m in self.all(name) if s > sure]], axis=0)

    def size(self, name):
        return self.met.get(name, {}).get("size")

    def looks(self, seen):
        """What that looks like, see Looks. seen: its outline on the map."""
        return max(self.every(), key=lambda o: alike(o["seen"], seen), default=dict(look=None))["look"]

    def like(self, name, seen):
        """How sure it is that what is there is that thing, by its looks alone (0 to 1)."""
        now, one = self.looks(seen), getattr(name, "looks", None)  # memory.py knows how that very one looks
        if now is None or one is None and name not in self.album.of:
            return 0
        return 1 / (1 + np.exp(-((now @ one - NEW) / SPREAD if one is not None else self.album.like(now[None])[name][0])))

    def there(self):
        """All that lies there, for somebody who can't see it: [(the names it goes by, its size, colour and pixel in words)]."""
        colours, out = cv2.remap(self.im, self.map, None, cv2.INTER_LINEAR), []
        for o in self.every():
            if ((m := o["seen"]) & self.inside).sum() > 60:
                it, (b, g, r) = Thing(m, max(0, LOW * np.percentile(self.high[m], 80)), self.eye.at), np.median(colours[m], axis=0).astype(int)
                wide, long = sorted(cv2.minAreaRect(np.argwhere(it.foot).astype(np.float32))[1])
                out.append(([o["name"]] * (o["name"] is not None), f"{long:.0f} x {wide:.0f} mm, {it.high:.0f} high, #{r:02x}{g:02x}{b:02x}, at the pixel {self.pixel(it.at)}"))
        return out

    def called(self, name, pixel):
        """That name is for the thing at that pixel from now on, whichever way it lies there."""
        near = [(max(0, -cv2.pointPolygonTest(o["line"], tuple(map(float, pixel)), True)), len(o["line"]), i) for i, o in enumerate(self.every())]
        off, _, i = min(near, default=(np.inf, 0, 0))
        if off > 15:  # pixels
            raise Refused(f"there is no thing at the pixel {tuple(pixel)}")
        it = self.single[i]
        self.met.setdefault(name, dict(note="", size=None))
        self.album.tell(name, it["look"])
        self.pointed[name], it["views"] = it["seen"], {}
        self.single, self.known = self.named([o["outline"] for o in self.single]), {word: found for word, found in self.known.items() if word in WORDS}

    def thing(self, mask, sides):
        """What has that outline. sides: its three, if they are known."""
        high = np.percentile(self.high[mask], 80)
        ways = [Thing(mask, side, self.eye.at, True) for side in sides or ()]  # it may lie, or stand on one end. What points away from the camera looks the same either way, but for its height
        return min(ways, key=lambda t: t.misfit(sides) + abs(t.high - high) / 2) if sides else Thing(mask, LOW * high, self.eye.at)

    def things(self, name):
        """All things of that name in reach."""
        found, sides = [], self.size(name)
        masks = [m for s, m in self.all(name) if s > SURE]
        if hasattr(name, "spot"):  # memory.py knows how that very one looks
            masks += [o["seen"] for o in self.every() if (o["seen"] & self.inside).sum() > 60 and self.like(name, o["seen"]) > SURE]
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
        if not np.corrcoef(near[desk], 1 / self.ahead[desk])[0, 1] >= .7:  # nor is there anything to go by in the dark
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
