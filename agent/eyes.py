"""From pixels to places on the desk. The arm shows its own tip to the camera at places it knows, somebody says where the tip is
in each picture, and a pinhole camera is fitted to that: where it is, which way it looks and how far it is zoomed in. A real
lens also bends straight lines: leaving that out costs about half a millimetre.

The places are the arm's own idea of where its tip was. That is up to a centimetre off, but much the same way each time it goes
back to a place, so a camera that has learnt the arm's idea of the desk sends it back to what it saw.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SHOWN = [(130, -50, 0), (130, 0, 0), (130, 50, 0), (170, -30, 0), (170, 30, 0), (210, -50, 0), (210, 0, 0), (210, 50, 0), (250, -25, 0), (250, 25, 0),  # on the desk
         (150, -25, 70), (150, 35, 70), (220, -40, 70), (220, 0, 70), (220, 40, 70), (180, 0, 110)]  # mm from the base, deg to the left, mm up
REACH = 400  # mm from the middle of the arm's base. The last 7 cm only with the gripper leaning
CHANGED = 12  # how different two colours are: the eraser and the desk are 24 apart
TURN = -90  # deg: the jaws side by side for a camera that faces the arm, the fixed finger on the picture's right. At 90 a wrist camera's plate hits the shoulder


def level(desk, x, y):
    """How high the desk is at (x, y), in the arm's idea of things: that also changes with how far out it reaches."""
    return desk[0] + desk[1] * np.hypot(x, y) + desk[2] * y


class Eye:
    def __init__(self, camera, desk, size, bent=0.):
        """camera: a rotation vector, a position (mm) and the log of the focal length (pixels). desk: for level(). size: the picture's, (w, h).
        bent: how much the lens bends straight lines: what it shows s from the middle lies in the direction s / (1 + bent s^2)."""
        self.camera, self.desk, self.size, self.bent = np.asarray(camera, float), np.asarray(desk, float), tuple(size), bent
        self.R, self.at, self.f = Rotation.from_rotvec(self.camera[:3]).as_matrix(), self.camera[3:6], np.exp(self.camera[6])

    def pixel(self, p):
        """Where a place (x, y, z mm) is in the picture. Takes one or many."""
        c = (np.asarray(p, float) - self.at) @ self.R  # right, down, ahead
        u = c[..., :2] / c[..., 2:]
        return 2 * u / (1 + np.sqrt(1 - 4 * self.bent * (u ** 2).sum(-1, keepdims=True))) * self.f + np.array(self.size) / 2

    def reach(self):
        """The part of the picture that shows the desk in the arm's reach, as 0 and 1."""
        ring = [(r * np.cos(a), r * np.sin(a)) for r, way in ((110, 1), (REACH, -1)) for a in np.radians(np.arange(-90, 91, 5))[::way]]
        ring = self.pixel([(x, y, level(self.desk, x, y)) for x, y in ring])
        return cv2.fillPoly(np.zeros(self.size[::-1], np.uint8), [np.int32(ring)], 1)

    def place(self, pixel, high=0.):
        """The place (x, y) that a pixel shows, `high` mm over the desk. Takes one or many."""
        s = (np.asarray(pixel, float) - np.array(self.size) / 2) / self.f
        ray = np.concatenate([s / (1 + self.bent * (s ** 2).sum(-1, keepdims=True)), np.ones_like(s[..., :1])], -1) @ self.R.T
        z = 0
        for _ in range(4):
            x, y = (self.at + ray * ((z - self.at[2]) / ray[..., 2])[..., None]).T[:2]
            z = level(self.desk, x, y) + high
        return np.array([x, y]).T


def carried(camera, tip, turn, desk):
    """The wrist's camera as an Eye, for when the tip is there (mm) and the gripper is turned like that (a matrix). camera: how it sits in the gripper, as an
    Eye has it, and how much its lens bends."""
    turned = Rotation.from_matrix(turn @ Rotation.from_rotvec(camera[:3]).as_matrix()).as_rotvec()
    return Eye([*turned, *(tip + turn @ np.asarray(camera[3:6])), camera[6]], desk, (1280, 720), camera[7])


def colour(im):
    """Its colours, without how bright they are: shadows and the webcam's exposure change that."""
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    return (lab[..., 1:] - 128) * 100 / (lab[..., :1] + 30)


def unlike(before, now):
    """Which pixels have another colour than before, or are a lot brighter or darker: a white thing on a grey desk."""
    return (np.linalg.norm(colour(before) - colour(now), axis=2) > CHANGED) | (cv2.absdiff(cv2.blur(before, (9, 9)), cv2.blur(now, (9, 9))).max(2) > 35)


def changes(before, now, where):
    """The pixels around which the desk has another colour than before, only `where` that is 1."""
    off = np.uint8(np.linalg.norm(colour(before[::2, ::2]) - colour(now[::2, ::2]), axis=2) > CHANGED) * where[::2, ::2]
    _, _, blobs, middles = cv2.connectedComponentsWithStats(cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    return [tuple(int(2 * v) for v in at) for at, blob in zip(middles[1:], blobs[1:]) if blob[4] > 75]


def shift(before, now):
    """How far the whole picture has moved in between (pixels)."""
    small = [np.float32(cv2.cvtColor(im[::2, ::2], cv2.COLOR_BGR2GRAY)) for im in (before, now)]
    return 2 * np.hypot(*cv2.phaseCorrelate(*small)[0])


def faint(im):
    """How steep a picture is across and down, with the lines of clear plastic about as strong as those of what lies in it: for ring()."""
    grey = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
    slopes = np.stack([cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)], -1)
    steep = np.linalg.norm(slopes, axis=2)
    usual = cv2.blur(steep, (31, 31)) + 4  # what lies in it has far stronger edges than the cup
    return slopes * (np.minimum(1, 2.5 * usual / np.maximum(steep, .001)) / usual)[..., None]


def ring(slopes, eye, near, rim, foot, high, reach=60):
    """Where an open cup stands that one can look through, by the faint lines of its rim and its foot: (how sure, (x, y) mm), the best within `reach` mm of `near`. slopes: faint(picture).
    rim, foot: how wide they are (mm), foot 0: something in there may hide it, so go by the rim. high: how high the rim is. Over .8 it is that, if it has that size:
    on a night's pictures a cup said to be 5 mm lower than it was came out up to 10 cm off."""
    w = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    round_, best = np.c_[np.cos(w), np.sin(w)], np.asarray(near, float)
    for step, far in ((2, reach), (.7, 3)):
        at = best + np.stack(np.meshgrid(*[np.arange(-far, far + .1, step)] * 2), -1).reshape(-1, 2)
        sure = 0
        for wide, z, counts in ((rim, high, .6), (foot, 1, .4)) if foot else ((rim, high, 1),):
            p = eye.pixel(np.dstack([at[:, None] + wide / 2 * round_, np.repeat(z + level(eye.desk, *at.T)[:, None], 60, 1)]))
            on = np.roll(p, -1, 1) - np.roll(p, 1, 1)
            on /= np.linalg.norm(on, axis=2, keepdims=True)
            seen = ((p > 2) & (p < np.array(eye.size) - 3)).all(2)
            i, j = np.int32(np.where(seen[..., None], p, 3).round()).transpose(2, 0, 1)
            sure = sure + counts * np.minimum(np.abs(slopes[j, i, 1] * on[..., 0] - slopes[j, i, 0] * on[..., 1]) * seen, 2.2).mean(1)
        best = at[sure.argmax()]
    return float(sure.max()), best


def close_up(im, eye, tip):
    """The part of the side camera's picture around the fingertips (mm), twice as large, with a thin plumb line on either side of them: so one sees whether something leans.
    None if they aren't in the picture."""
    u, v = eye.pixel(tip)
    if not (0 < u < eye.size[0] and 0 < v < eye.size[1]):
        return None
    left, top = [int(np.clip(at - size / 2, 0, full - size)) for at, size, full in ((u, 400, eye.size[0]), (v, 300, eye.size[1]))]
    im = cv2.resize(im[top:top + 300, left:left + 400], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for beside in (-32, 32):  # mm
        ends = eye.pixel([[*(tip[:2] + beside * eye.R[:2, 0]), level(eye.desk, *tip[:2]) + z] for z in (0, 75)])
        a, b = [tuple(int(round(p)) for p in 2 * (end - (left, top))) for end in ends]
        cv2.line(im, a, b, (0, 235, 255), 1, cv2.LINE_AA)
    return im


def lean(pictures, eye, foot, parts, held=None, room=(26, 26)):
    """How far something upright leans: its top towards the arm (deg), and how sure that is (1: not at all). By its outline on two sides, in pictures by the side camera that show the same. foot:
    where the middle of its foot should be. parts: what it is made of from its foot up, [(round or square, how wide across the way out from the arm, how thick along it, how long)] (mm).
    held: how high fingertips hide a bit of it. room: no further than that away from the arm, and towards it (deg): there something stands."""
    x, y = foot
    out, base = np.array([x, y, 0]) / np.hypot(x, y), np.array([x, y, level(eye.desk, x, y)])
    beside, sight = np.array([-out[1], out[0], 0]), (base - eye.at) * [1, 1, 0]
    square_on, ends = np.array([-sight[1], sight[0], 0]) / np.linalg.norm(sight), np.cumsum([p[3] for p in parts])
    tall = np.arange(4, ends[-1] - 3, 1.5)
    if held is not None:
        tall = tall[(tall < held - 10) | (tall > held + 12)]
    tall = tall[np.linspace(0, len(tall) - 1, 24).astype(int)][:, None]
    of = [parts[min(k, len(parts) - 1)] for k in np.searchsorted(ends, tall[:, 0])]
    round_, wide, high = np.array([[p[0] == "round"] for p in of]), np.array([[p[1] / 2] for p in of]), np.array([[p[2] / 2] for p in of])
    degs, sides = np.arange(-round(room[0]), round(room[1]) + 1), []
    for a in np.radians(degs):
        up, along = np.array([0, 0, np.cos(a)]) - np.sin(a) * out, np.array([0, 0, np.sin(a)]) + np.cos(a) * out
        rim = eye.pixel(np.array([base + tall * up + np.where(round_, j * wide * (square_on - square_on @ up * up), i * high * along + j * wide * beside) for i in (-1, 1) for j in (-1, 1)]))
        k = np.arange(len(tall))
        sides.append((rim[rim[..., 0].argmax(0), k], rim[rim[..., 0].argmin(0), k]))  # what is furthest to the right and to the left of it in that picture
    sides = np.array(sides)
    corner = np.maximum(np.floor(sides.min((0, 1, 2)) - 24), 0).astype(int)
    end = np.ceil(sides.max((0, 1, 2)) + 24).astype(int)
    off = np.stack(np.meshgrid(np.arange(-16, 17, 2), np.arange(-8, 9, 4), indexing="ij"), -1)  # pixels: it is never quite where it should be
    at = np.float32(sides[:, :, None, None] + off[:, :, None] - corner)  # by lean, side, that, and height
    least = np.minimum if held is None else lambda near, far: far  # what stands behind it in a row has edges too. With the hand gone nothing hides its own one towards the arm, so that has to be there
    fits = 0
    for im in pictures:
        lab = cv2.cvtColor(np.float32(cv2.GaussianBlur(im[corner[1]:end[1], corner[0]:end[0]], (0, 0), 1.2)) / 255, cv2.COLOR_BGR2LAB)
        steps = np.clip(np.dstack([cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8 * k for c, k in enumerate((1, 1.2, 1.2))]), -6, 6)
        seen = cv2.remap(steps, at.reshape(-1, len(tall), 2), None, cv2.INTER_LINEAR).reshape(*at.shape[:-2], 4, len(tall) // 4, 3).mean(-2)  # of each quarter of its height

        def side(k, sign):  # there it gets darker, or brighter, all along the edge
            one = np.maximum(sign * seen[:, k, ..., 0], 0) + np.linalg.norm(seen[:, k, ..., 1:], axis=-1) / 2
            return .6 * one.min(-1) + .4 * one.mean(-1)
        fits = fits + np.maximum(*[(near := side(0, -s)) + least(near, side(1, s)) / 2 for s in (1, -1)])  # it is brighter than what is behind it, or darker
        edge = np.linalg.norm(seen, axis=-1)  # or, as clear plastic is, brighter here and darker there. A quarter may be hidden
        near, far = np.moveaxis(.3 * np.sort(edge, -1)[..., 1] + .2 * edge.mean(-1), 1, 0)
        fits = fits + near + least(near, far)
    best = fits.max((1, 2))
    k = int(best.argmax())
    a, b, c = best[[max(k - 1, 0), k, min(k + 1, len(best) - 1)]]
    return float(degs[k] + (.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0)), float(b / max(best[abs(degs - degs[k]) > 5].max(), 1e-6))


def hulls(eye, x, y, parts):
    """What each part of something upright at (x, y) covers in that camera's picture (pixels). parts: as for lean()."""
    out = np.array([x, y]) / np.hypot(x, y)
    beside, z, found = np.array([-out[1], out[0]]), level(eye.desk, x, y), []
    turns, corners = np.linspace(0, 2 * np.pi, 24, endpoint=False), np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    for kind, wide, high, long in parts:
        foot = (x, y) + (np.c_[np.cos(turns), np.sin(turns)] * wide / 2 if kind == "round" else corners @ [out * high / 2, beside * wide / 2])
        found.append(cv2.convexHull(np.float32(eye.pixel(np.r_[np.c_[foot, np.full(len(foot), z)], np.c_[foot, np.full(len(foot), z + long)]])))[:, 0])
        z += long
    return found


def fitted(eye, line, near, parts):
    """Where something upright stands (x, y), by its outline in one picture (pixels), and how much of that outline and of its shape there is shared, 0 to 1. near: where it is looked for, up to 4 cm around."""
    small = 320 / eye.size[0]
    seen = np.zeros((round(eye.size[1] * small), 320), np.uint8)
    cv2.fillPoly(seen, [np.int32(np.round(np.float32(line) * small))], 1)

    def shared(at):
        drawn = np.zeros_like(seen)
        for hull in hulls(eye, *at, parts):
            cv2.fillConvexPoly(drawn, np.int32(np.round(hull * small)), 1)
        return (seen & drawn).sum() / max((seen | drawn).sum(), 1)
    at = np.array(near, float)
    for step, reach in ((10, 40), (4, 8), (1.5, 3)):
        best, at = max(((shared(p), p) for p in at + np.stack(np.meshgrid(*[np.arange(-reach, reach + .1, step)] * 2), -1).reshape(-1, 2)), key=lambda found: found[0])
    return at, best


def steep(im):
    """How steep a picture is across and down: so soft that a guess needn't be on the edges yet, and then sharp."""
    labs = [cv2.cvtColor(np.float32(cv2.GaussianBlur(im, (0, 0), soft)) / 255, cv2.COLOR_BGR2LAB) * np.float32([1, 1.2, 1.2]) for soft in (5, 1.5)]
    return [[np.clip(cv2.Sobel(lab, cv2.CV_32F, *way, ksize=3) / 8, -6, 6) for way in ((1, 0), (0, 1))] for lab in labs]


def settled(views, near, shape, round_=False):
    """Where something is by its edges in pictures from several sides: (x, y, how it is turned), and how strong they are there in each. views: [(eye, steep(picture))]. near: at most 1 cm and 10 deg off.
    shape(turn): the closed lines that show of it, as points around its middle over the desk (mm). round_: it looks the same however it is turned."""
    def fits(eye, steps, at, turn):
        """How well its outline and its lines fit at these places, turned like that."""
        lines, sure = shape(turn), 0
        pixels = eye.pixel(np.concatenate(lines)[None] + np.c_[at, level(eye.desk, at[:, 0], at[:, 1])][:, None])
        if not np.isfinite(pixels).all():  # that is beside the camera's lens
            return np.zeros(len(at))
        around = cv2.convexHull(np.float32(pixels[len(at) // 2]), returnPoints=False)[:, 0]
        ends = np.cumsum([len(line) for line in lines])
        for points, much in [(around, 1), *((np.arange(end - len(line), end), .6) for line, end in zip(lines, ends))]:
            a, b = pixels[:, points], pixels[:, np.roll(points, -1)]
            far = np.r_[0, np.cumsum(np.linalg.norm(b[0] - a[0], axis=1))]
            s = np.linspace(0, far[-1], 160, endpoint=False)
            k = np.searchsorted(far, s, "right") - 1
            along = (b - a)[:, k]
            p = np.float32(a[:, k] + along * ((s - far[k]) / np.maximum(far[k + 1] - far[k], 1e-6))[None, :, None])
            across = np.stack([-along[..., 1], along[..., 0]], -1) / np.maximum(np.linalg.norm(along, axis=-1, keepdims=True), 1e-6)
            gx, gy = [cv2.remap(step, p, None, cv2.INTER_LINEAR) for step in steps]
            edge = np.linalg.norm(gx * across[..., :1] + gy * across[..., 1:], axis=-1)
            sure = sure + much * np.sort(edge.reshape(len(at), 16, 10).mean(-1), 1)[:, 4:].mean(1)  # a quarter of it may be hidden, or as bright as what is behind it
        return sure
    best = [(*near, 0)]
    for reach, step, turn, k, keep in ((8, 4, 4, 0, 2), (4, 2, 2, 1, 1), (1, .5, .7, 1, 1)):
        found = []
        for x, y, was, _ in best:
            at = np.stack(np.meshgrid(*[np.arange(-reach, reach + .1, step)] * 2), -1).reshape(-1, 2) + [x, y]
            for more in (0,) if round_ else range(-2, 3):
                sure = sum(fits(eye, steps[k], at, was + turn * more) for eye, steps in views)
                found += [(*at[i], was + turn * more, sure[i]) for i in np.argsort(-sure)[:3]]
        best = sorted(found, key=lambda f: -f[3])[:keep]
    x, y, turn, _ = map(float, best[0])
    return (x, y, turn), [float(fits(eye, steps[1], np.array([[x, y]]), turn)[0]) for eye, steps in views]


def outline(eye, x, y, parts):
    """Around something upright at (x, y) in that camera's picture: its pixels, and which way is inwards there. parts: as for lean()."""
    shapes = hulls(eye, x, y, parts)
    corner = np.floor(np.concatenate(shapes).min(0)) - 4
    whole = np.zeros(np.ceil(np.concatenate(shapes).max(0) + 5 - corner).astype(int)[::-1], np.uint8)
    for hull in shapes:
        cv2.fillConvexPoly(whole, np.int32(np.round((hull - corner) * 8)), 255, cv2.LINE_8, 3)
    line = max(cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
    soft = np.float32(cv2.GaussianBlur(whole, (0, 0), 2))
    inwards = np.dstack([cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)])[line[:, 1], line[:, 0]]
    return line + corner, inwards / np.maximum(np.linalg.norm(inwards, axis=1, keepdims=True), 1e-6)


def place(views, near, parts):
    """Where something upright stands (x, y), and how much better its outline fits the edges in all views there than 1 cm beside it. views: [(eye, picture)]. It is looked for up to 3 cm around near."""
    known = []
    for eye, im in views:
        line = outline(eye, *near, parts)[0]
        a, b = np.maximum(line.min(0) - 110, 0).astype(int), np.minimum(line.max(0) + 110, eye.size).astype(int)
        lab = cv2.cvtColor(np.float32(cv2.GaussianBlur(im[a[1]:b[1], a[0]:b[0]], (0, 0), 1.5)) / 255, cv2.COLOR_BGR2LAB) * np.float32([1, 1.2, 1.2])
        known.append((eye, a, [np.clip(cv2.Sobel(lab, cv2.CV_32F, *way, ksize=3) / 8, -6, 6) for way in ((1, 0), (0, 1))]))

    def fits(at):
        sure = 0
        for eye, corner, steps in known:
            line, inwards = outline(eye, *at, parts)
            inside = ((line > 3) & (line < np.array(eye.size) - 4)).all(1)
            if inside.mean() < .3:
                return 0
            line, inwards = line[inside], inwards[inside]
            across, down = [cv2.remap(step, np.float32(line - corner)[:, None], None, cv2.INTER_LINEAR)[:, 0] for step in steps]
            edge = np.linalg.norm(across * inwards[:, :1] + down * inwards[:, 1:], axis=1)
            sure += np.sort([part.mean() for part in np.array_split(edge, 16)])[4:].mean()  # a quarter of it may be hidden, or as bright as what is behind it
        return sure
    at, best = np.array(near, float), 0
    for step, reach in ((6, 24), (3, 3), (1.5, 1.5), (.8, .8)):
        best, at = max(((fits(p), p) for p in at + np.stack(np.meshgrid(*[np.arange(-reach, reach + .1, step)] * 2), -1).reshape(-1, 2)), key=lambda found: found[0])
    return at, best / max(fits(at + 10 * np.array([np.cos(a), np.sin(a)])) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False))


def sheet(pictures, times, near=False):
    """Six pictures by the same camera on one sheet, in time from left to right, three in a row, each with its time (s). near: only the part around what moves at first."""
    h, w = pictures[0].shape[:2]
    left, top, size = 0, 0, w
    if near:
        a, b, c = [cv2.blur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 9)) for im in pictures[:3]]
        moved = np.argwhere(np.maximum(cv2.absdiff(a, b), cv2.absdiff(b, c)) > 18)
        if len(moved) > 50:
            (y0, x0), (y1, x1) = np.percentile(moved, (3, 97), axis=0)
            size = int(np.clip(1.7 * max(x1 - x0, (y1 - y0) * w / h), .4 * w, w))
            left, top = [int(np.clip((p + q) / 2 - s / 2, 0, full - s)) for p, q, s, full in ((x0, x1, size, w), (y0, y1, size * h // w, h))]
    cells = []
    for im, t in zip(pictures, times):
        cell = cv2.resize(im[top:top + size * h // w, left:left + size], (512, 512 * h // w), interpolation=cv2.INTER_AREA if size > 512 else cv2.INTER_CUBIC)
        for color, thick in (((0, 0, 0), 4), ((0, 235, 255), 1)):
            cv2.putText(cell, f"{t:+.1f} s", (8, 24), 0, .7, color, thick, cv2.LINE_AA)
        cells.append(cv2.copyMakeBorder(cell, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:6])])


def show(hands, picture):
    """Takes the tip to each of SHOWN. Returns a picture from each, and the arm's idea of where its tip was."""
    hands.run(hands.park())
    hands.shut, hands.desk = hands.run(hands.meet()), np.zeros(3)
    hands.run(hands.jaw(60))  # so that the other finger isn't in front of the tip, nor on the desk before it
    pictures, places = [], []
    for r, angle, z in SHOWN:
        angle = min(angle, -hands.kin.lo[0] - 3)
        at = r * np.cos(np.radians(angle)), r * np.sin(np.radians(angle))
        turn = max(TURN, angle - 110)  # further, and a camera on the wrist pulls its cable out
        if z:
            q = hands.line([(*at, z)], turn)[0]
            hands.run(hands.go(q))
            hands.run(hands.settle(q))
            places.append(hands.tip())
        else:
            places.append(hands.run(hands.touch(at, turn)))
        pictures.append(picture())
        if not z:
            hands.run(hands.go(hands.line([(*at, 60)], turn)[0], .5))
    hands.run(hands.park())
    return pictures, np.array(places)


def fit(pixels, places, size):
    """The Eye that best explains seeing places (n, 3) at pixels (n, 2). A few bad ones among them do little harm. The ones on the
    desk count most: that is where the arm picks things up, and in the air its own weight pulls it elsewhere."""
    pixels, places = np.asarray(pixels, float), np.asarray(places, float)
    low = places[[z == 0 for *_, z in SHOWN]] if len(places) == len(SHOWN) else places[places[:, 2] < 30]
    weight = np.where(places[:, 2:] < 30, 1, .3)
    desk = np.linalg.lstsq(np.c_[np.ones(len(low)), np.hypot(*low.T[:2]), low[:, 1]], low[:, 2], rcond=None)[0]
    middle, ends = places.mean(0), []
    for turn in np.radians(range(0, 360, 45)):  # it looks at the middle of the places, from one side or another
        for up in np.radians([25, 65]):
            z = -np.array([np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)])
            x = np.cross(z, [0, 0, 1]) / np.cos(up)
            start = np.r_[Rotation.from_matrix(np.c_[x, np.cross(z, x), z]).as_rotvec(), middle - 550 * z, np.log(1.3 * size[0])]
            ends.append(least_squares(lambda c: ((Eye(c, desk, size).pixel(places) - pixels) * weight).ravel(), start, x_scale=[.1, .1, .1, 100, 100, 100, .1],
                                      loss="soft_l1", f_scale=3, max_nfev=200))
    return Eye(min(ends, key=lambda e: e.cost).x, desk, size)
