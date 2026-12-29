"""plain.py: what the desk looks like with nothing on it, as its camera has seen it place by place. What a picture shows beyond that stands out, also if it is clear plastic that hardly shows in the picture
itself. So something whose shape is known can be found there: drawn at every place and turned every way, the one that covers what stands out, edge upon edge, is it."""
from pathlib import Path

import cv2
import numpy as np

import eyes

GAIN = 1.5  # what is beyond the bare desk is made that much stronger
SHARP = 5  # how steep (grey levels a pixel) an edge has to be. A shadow has none like that
SPECK = 40  # what is smaller (pixels) is noise
THERE = 1.2, .9  # that well fits() what is there, by one camera and by two. Of 100 places without a cup one came out better by one, and none by two
SMALL = 8  # the first search is in a picture that many times smaller
AWAY = 24  # pixels: by so much a camera at the side may have been nudged


class Plain:
    def __init__(self, file=None):
        self.file, self.im, self.n, self.odd = file and Path(file), None, None, 0  # n: how many looks have shown it bare there, up to 8. 0: none. odd: how many of the last ones didn't look like it at all
        if file and (kept := cv2.imread(str(file), cv2.IMREAD_UNCHANGED)) is not None:
            self.im, self.n = kept[..., :3].astype(np.float32), kept[..., 3].astype(np.int32) // 30

    def like(self, im, part=np.s_[:, :]):
        """The empty scene as it would be in this picture, or in a part of it: as bright, for lamps and the camera's own setting change that, and moved by the pixel or two by which somebody has nudged the camera."""
        known = cv2.resize(np.uint8(self.n > 0), None, fx=.25, fy=.25, interpolation=cv2.INTER_NEAREST) > 0
        a, b = [cv2.resize(np.uint8(np.clip(v, 0, 255)), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for v in (self.im, im)]
        grey = [np.float32(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) * known) for v in (a, b)]
        (right, down), sure = cv2.phaseCorrelate(*grey, cv2.createHanningWindow(known.shape[::-1], cv2.CV_32F))
        bright = [np.median(b[known][:, c]) / max(1, np.median(a[known][:, c])) for c in range(3)] if known.sum() > 1000 else 1
        rows, columns = [range(s.start or 0, s.stop or size) for s, size in zip(part, im.shape)]
        if sure > .15 and .07 < np.hypot(right, down) < 3:
            way = np.float32([(1, 0, 4 * right - columns.start), (0, 1, 4 * down - rows.start)])
            return cv2.warpAffine(self.im, way, (len(columns), len(rows)), borderMode=cv2.BORDER_REPLICATE) * bright
        return self.im[part] * bright

    def strange(self, im, bare):
        """Whether it doesn't look like that at all any more: the camera has been moved, or that is another light, or somebody stands in front of it. bare: where there should be nothing else in the picture."""
        known = bare & (self.n > 0) if self.im is not None else bare & False
        return known.sum() > 20000 and np.median(np.abs(im.astype(np.float32) - self.like(im)).max(2)[known]) > 18  # as a rule it is 5 to 12, and 21 once somebody had moved the camera

    def known(self):
        """The empty scene as a picture, black where nobody has seen it yet."""
        return np.uint8(np.clip(self.im, 0, 255) * (self.n > 0)[..., None])

    def follow(self, old, new):
        """The camera has been moved: what it was there as an Eye, and what it is now. The desk is flat, so it can be drawn as it looks from there."""
        places = np.array([(x, y, eyes.level(old.desk, x, y)) for x in (60, 390) for y in (-300, 300)])
        way = cv2.findHomography(old.pixel(places), new.pixel(places))[0]
        self.im, self.n = cv2.warpPerspective(self.im, way, tuple(old.size)), cv2.warpPerspective(np.uint8(self.n), way, tuple(old.size), flags=cv2.INTER_NEAREST).astype(np.int32)

    def keep(self, im, bare):
        """One more look. bare: where there is nothing in the picture but that scene."""
        self.odd = self.odd + 1 if self.strange(im, bare) else 0
        if 0 < self.odd < 5:  # that may pass
            return
        im = im.astype(np.float32)
        if self.odd or self.im is None or self.im.shape != im.shape:
            self.im, self.n, self.odd = im.copy(), np.zeros(im.shape[:2], np.int32), 0
        scene, n = self.like(im).astype(np.float32), np.minimum(self.n + bare, 8)
        off, new = im - scene, bare & (self.n == 0)
        scene[new], off[new] = im[new], 0
        much = np.where(np.abs(off).max(2) < 15, 1 / np.maximum(n, 1), .05)  # something clear that nobody has seen may lie there. If it was there from the beginning it fades
        self.im, self.n = scene + off * np.float32(much * bare)[..., None], n
        if self.file:
            cv2.imwrite(str(self.file), np.dstack([np.clip(self.im, 0, 255), self.n * 30]).astype(np.uint8))

    def beyond(self, im, part=np.s_[:, :], sharp=None):
        """What a picture shows beyond the empty scene, or a part of it, on grey. Where nobody has seen that yet it is as it was. sharp: that part, as the mean of several pictures."""
        sharp = im[part] if sharp is None else sharp
        if self.im is None:
            return sharp
        off = sharp.astype(np.float32) - self.like(im, part)
        return np.where((self.n[part] > 0)[..., None], np.clip(128 + GAIN * off, 0, 255), sharp).astype(np.uint8)


def edges(beyond):
    """Where that has edges, as a mask without specks."""
    soft = cv2.GaussianBlur(beyond, (0, 0), 1.5).astype(np.float32)
    m = np.uint8(np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=1 / 8)).max(2) > SHARP)
    _, which, stats, _ = cv2.connectedComponentsWithStats(m)
    return (stats[:, cv2.CC_STAT_AREA] > SPECK)[which] & (m > 0)


def filled(edges):
    """What is inside of edges. Of clear plastic hardly more than its rim may show."""
    m = cv2.morphologyEx(np.uint8(edges), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return cv2.drawContours(m, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)


def around(inside, width):
    """A band around it, a little off its edge."""
    return cv2.dilate(inside, np.ones((2 * width + 3,) * 2)) - cv2.dilate(inside, np.ones((3, 3)))


class View:
    """The part of a camera's picture around a place, and what stands out there. As an Eye it only knows that part."""
    def __init__(self, eye, near, reach):
        """near and reach: something within so many mm of there will be looked for."""
        w = np.tile(np.linspace(0, 2 * np.pi, 16), 2)
        p = np.c_[near[0] + (reach + 50) * np.cos(w), near[1] + (reach + 50) * np.sin(w), np.repeat([0, 100], 16)]
        front = (p - eye.at) @ eye.R[:, 2] > 60
        with np.errstate(invalid="ignore"):
            p = eye.pixel(p)
        if not front.all() or np.isnan(p).any():  # a part of it is behind the camera or beside its lens
            p = np.array([(0, 0), eye.size])
        (left, top), (right, below) = [np.clip(v, 0, eye.size).astype(int) // SMALL * SMALL for v in (p.min(0), p.max(0))]
        self.eye, self.desk, self.corner, self.size = eye, eye.desk, np.array([left, top]), (int(right - left), int(below - top))
        self.part, self.shows = np.s_[int(top):int(below), int(left):int(right)], min(self.size) > 60
        self.off = np.zeros(2)  # by so many pixels its camera is not where it is said to be: see nudge()

    def show(self, beyond, hidden=None):
        """beyond: what stands out in that part: see Plain. hidden: where the arm or something else is in front, in the whole picture."""
        full = edges(beyond)
        self.seen = np.ones(full.shape, bool) if hidden is None else ~hidden[self.part]
        self.stuff, self.steps = filled(full & self.seen), eyes.steep(beyond)
        return self

    def pixel(self, places):
        return self.eye.pixel(places) - self.corner + self.off

    def nudge(self, lines, x, y):
        """Somebody may have nudged that camera a little. So it is moved to where these lines, of something at (x, y), are most on edges, up to AWAY pixels."""
        self.off = np.zeros(2)
        p = self.pixel(np.concatenate(lines) + [x, y, eyes.level(self.desk, x, y)])
        for step, reach, (across, down) in zip((4, 1), (AWAY, 4), self.steps):
            steep, w = np.hypot(np.linalg.norm(across, axis=2), np.linalg.norm(down, axis=2)), np.arange(-reach, reach + 1, step)
            ways = self.off + np.stack(np.meshgrid(w, w), -1).reshape(-1, 2)
            on = cv2.remap(steep, np.float32(p[None] + ways[:, None]), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            self.off = ways[on.mean(1).argmax()]

    def place(self, pixel, high=0.):
        return self.eye.place(np.asarray(pixel) - self.off + self.corner, high)

    def covers(self, lines, x, y):
        """How much of what is inside of these lines stands out, less how much does around them: 1 is all of it and nothing else. None: too much of that is hidden."""
        p = self.pixel(np.concatenate(lines) + [x, y, eyes.level(self.desk, x, y)])
        (left, top), (right, below) = [np.clip(v, 0, self.size) for v in (np.int32(p.min(0)) - 24, np.int32(p.max(0)) + 25)]
        if min(right - left, below - top) < 30:
            return None
        part = np.s_[top:below, left:right]
        inside = cv2.fillConvexPoly(np.zeros((below - top, right - left), np.uint8), cv2.convexHull(np.int32(np.round(p - [left, top]))), 1)
        here, there = [(m > 0) & self.seen[part] for m in (inside, around(inside, 16))]
        return float(self.stuff[part][here].mean() - (self.stuff[part][there].mean() if there.any() else 0)) if here.sum() > .5 * inside.sum() > 0 else None


def rough(view, lines, turns, near, reach, most=3):
    """Where that shape may be, in a small picture: [(how well it covers what stands out, x, y, turn)], the best first and no two that are nearly the same."""
    size = view.size[0] // SMALL, view.size[1] // SMALL
    small, seen = [cv2.resize(np.float32(m), size, interpolation=cv2.INTER_AREA) for m in (view.stuff & view.seen, view.seen)]
    j, i = np.mgrid[:size[1], :size[0]]
    x, y = np.moveaxis(view.place(np.c_[i.ravel(), j.ravel()] * SMALL + SMALL / 2).reshape(size[1], size[0], 2), 2, 0)

    def best(turn, near, reach):
        there = np.hypot(x - near[0], y - near[1]) <= reach
        rows, columns = [np.flatnonzero(there.any(k)) for k in (1, 0)]
        if not len(rows):
            return -1., *near, turn
        middle = np.array([*near, eyes.level(view.desk, *near)])
        p = (view.pixel(np.concatenate(lines(turn)) + middle) - view.pixel(middle)) / SMALL
        r = int(np.ceil(np.abs(p).max())) + 3 + 16 // SMALL
        inside = cv2.fillConvexPoly(np.zeros((2 * r + 1,) * 2, np.uint8), cv2.convexHull(np.int32(np.round(p + r))), 1)
        part = np.s_[max(rows[0] - r, 0):rows[-1] + r + 1, max(columns[0] - r, 0):columns[-1] + r + 1]
        fill, much, ring, room = [cv2.filter2D(m[part], -1, w.astype(np.float32), borderType=cv2.BORDER_CONSTANT) for w in (inside, around(inside, 32 // SMALL // 2)) for m in (small, seen)]
        score = np.where(there[part] & (much > .5 * inside.sum()), fill / np.maximum(much, 1) - ring / np.maximum(room, 1), -1)
        at = np.unravel_index(score.argmax(), score.shape)
        return float(score[at]), float(x[part][at]), float(y[part][at]), turn

    out = []
    for _, u, v, turn in sorted((best(turn, near, reach) for turn in turns), reverse=True)[:3 * most]:  # what is high looks different from place to place, so once more as it looks there
        got = best(turn, (u, v), 50)
        if len(out) < most and got[0] > 0 and not any(np.hypot(got[1] - o[1], got[2] - o[2]) < 12 and abs((got[3] - o[3] + 180) % 360 - 180) < 20 for o in out):
            out.append(got)
    return out


def fits(views, shapes, near, reach):
    """For each of these shapes the place where it fits best: (how well, x, y, turn), or None. Over 0 it is there. views: the first one is from above. shapes: [(lines(turn): the closed lines that show of it, as
    points around its middle over the desk (mm), the turns to try, how the list has it: (x, y, turn), or None)]. near: only within `reach` mm of there."""
    def well(lines, x, y, turn, much):
        there = [c + .1 * m for v, m in zip(views, much) if (c := v.covers(lines(turn), x, y)) is not None]
        return float(np.mean(there)) - THERE[len(there) > 1] if there else -np.inf
    out = []
    for lines, turns, known in shapes:
        tries = [r[1:] for r in rough(views[0], lines, turns, near, reach)] + [known] * (known is not None)
        tries = sorted(((well(lines, *at, [0] * len(views)), *at) for at in tries), reverse=True)[:2]
        exact = []
        for _, *at in tries:
            for some in {1, len(views)}:  # by the camera above alone, and then by all
                for v in views[1:some]:
                    v.nudge(lines(at[2]), *at[:2])
                at, much = eyes.settled([(v, v.steps) for v in views[:some]], at, lines, len(turns) == 1)
            exact.append((well(lines, *at, much), *at))
        out.append(max(exact, default=None))
    return out
