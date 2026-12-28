"""How the arm can bring a thing from how it rests to how it shall rest: how to take it, and where to put it down in between if one grip won't do. Nothing in here is made for one kind of
thing or of move: it goes through all the ways to take hold of a box or a rod of that size, looks which of them the arm can reach where it is and where it shall go, and puts those first
that cost the least time and risk.

A thing is long along its own x (from its foot to its top), wide along y and high along z. face: which of these axes points up as it rests, and 1 or -1 for which end of it.
The hand: at is the middle between its fingertips, tilt how far it is from pointing down (0) to pointing level outwards (90), roll the wrist's. All in mm and deg, as reach() has them.
"""
import json
from collections import namedtuple
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

REACH = np.load(Path(__file__).with_name("reach.npy"))  # by how much the hand leans off that tilt at that place, not a number where it can't get to
OUT, OVER = np.arange(90, 436, 15), np.array([3, 12, 25, 42, 60, 80, 110, 140])  # its rows: how far out from the base, how high over the desk, then the tilt in steps of 15, and the roll:
ROLLS = [-110, -67, -22, 22]  # between those that it knows, which are -130, -90, -45, 0 and 45
WIDEST, WIDE, PALM = 50, 36, 40  # mm: what the jaws hold at all, and safely: further open they aren't parallel, and squeeze it out. And how far a thing gets in between them
SHORT, PAST, DEEP = 5, 7, 12  # mm: how far the fingertips reach beyond the middle of what they take, if there is no room for more. Else past its far side by that much, but no further than DEEP. Or just to
# its far side: that is where the desk is if they come from above, and they do come down on that, because the hand hangs lower than the arm thinks
STEP, PUSH = 9, 7  # s for taking a thing, carrying it and putting it down, and for pushing it over
SQUAT = .34  # what is broader than that for its height slides, and does not fall
TURNS = np.arange(0, 360, 15)
UP = np.array([0, 0, 1.])
FACES = [(2, 1), (2, -1), (1, 1), (1, -1), (0, 1), (0, -1)]

Pose = namedtuple("Pose", "x y z tilt roll")
Step = namedtuple("Step", "take put lean wide face x y turn push via", defaults=[None, ()])  # put: where the hand lets go. lean: how askew the thing is then, and falls flat. Then: how it rests.
# Or it isn't taken at all, and pushed over at its top: push is 1 for towards the arm, and -1 for away from it. via: poses on the way there, over what lies in between


AROUND = Path(__file__).parents[1] / "calibration" / "around.json"  # how far out it is free which way: [[deg, mm], ...]
HANGS = None  # twin.py puts a table here, for the arm of the physics copy hangs in its own way: by how much outwards and to its left, for each tilt in steps of 15 and each distance from 120 on in steps of 30


def hangs(x, y, tilt, astray=0.):
    """How far the hand really is from where it thinks it is there (mm, mm), if one that points down is right. The arm hangs in its joints and its hand is never quite as tilted as it thinks, and
    its servos don't feel that. astray: what the arm has measured of it with its hand level, see record.py."""
    r = np.hypot(x, y)
    if HANGS is None:
        return np.array(np.broadcast_arrays(x, y)) / r * astray * (1 - np.cos(np.radians(tilt)))
    i, k = np.clip(np.asarray(tilt) / 15, 0, 5.999), np.clip((r - 120) / 30, 0, 9.999)
    a, b, u, v = i.astype(int), k.astype(int), (i % 1)[..., None], (k % 1)[..., None]
    row = lambda a: HANGS[a, b] * (1 - v) + HANGS[a, b + 1] * v
    out, left = np.moveaxis(row(a) * (1 - u) + row(a + 1) * u, -1, 0)
    return np.array([out * x - left * y, out * y + left * x]) / r


def aimed(x, y, tilt=90, lies=False, astray=0.):
    """Where the hand has to think that it is to be at that place of the list, where something stands, or lies. The cameras have learnt places from the hand that points down."""
    p = np.array(np.broadcast_arrays(x, y, tilt)[:2], float)
    return p + (hangs(*p, 0, astray) if lies else hangs(*p, 90, astray) - p * astray / np.hypot(*p)) - hangs(*p, tilt, astray)


@lru_cache(1)
def around(changed):
    return np.transpose(json.loads(AROUND.read_text()))


def outside(x, y):
    """How far these places are beyond where something stands around the desk (mm, below 0 if it is free there)."""
    return np.hypot(x, y) - (np.interp(np.degrees(np.arctan2(y, x)), *around(AROUND.stat().st_mtime)) if AROUND.exists() else 999)


def turned(deg):
    return (deg + 180) % 360 - 180


def rest(face, turn=0.):
    """How a thing is turned that rests with that face up. turn: where its x points then, or its y if it stands. As record.solid() has it."""
    (k, up), c, s = face, np.cos(np.radians(turn)), np.sin(np.radians(turn))
    a, b = np.array([c, s, 0]), np.array([-s, c, 0])
    return np.c_[up * UP, a, up * b] if k == 0 else np.c_[a, up * b, up * UP] if k == 2 else np.c_[a, up * UP, -up * b]


def gets_to(x, y, z, tilt, roll):
    """By how much the hand leans off that tilt in each of these poses. Not a number: it can't get there. By the table, so give or take a few mm."""
    r, way, z = np.hypot(x, y), np.degrees(np.arctan2(y, x)), np.maximum(z, 3)
    i, a = np.clip(np.rint((r - OUT[0]) / 15).astype(int), 0, len(OUT) - 1), np.clip(np.rint(tilt / 15).astype(int), 0, 6)
    b, up = np.searchsorted(ROLLS, roll), np.clip(np.searchsorted(OVER, z), 0, len(OVER) - 1)
    off = np.maximum(np.abs(REACH[i, up, a, b]), np.abs(REACH[i, np.maximum(up - 1, 0), a, b]))
    ok = (r >= OUT[0]) & (r <= OUT[-1]) & (z <= OVER[-1]) & (roll >= -133) & (roll <= 48) & (way >= -63) & (way <= 108)
    return np.where(ok & (off <= np.where(a, 7, 12)), off, np.nan)


class Grips:
    """All the ways to take hold of a thing of that size, as the thing sees them: turn is how the hand is turned (its columns: the way the jaws close, the camera's side, back up the
    fingers), at where the middle between its fingertips is, and cost how shaky that is (s)."""

    def __init__(self, size, round_=False, astray=0.):
        self.half, self.round, self.astray = np.array(size, float) / 2, round_, astray
        turn, at, cost, wide = [], [], [], []
        for k in (0, 1) if round_ else (0, 1, 2):  # a rod looks the same from all sides
            if 2 * self.half[k] > WIDEST:
                continue
            i, j = [o for o in range(3) if o != k]
            box = self.half[[i, j]]
            along = [[0.] if h < 9 else sorted({0., *(s * u for s in (1, -1) for u in (.45 * h, h - 11, h - 6.5) if u > 5 and (u > .4 * h or h > 35))}) for h in box]
            spots = np.array([*product(*along)])
            edge = np.array([*product(np.linspace(-1, 1, 13), (-1, 1))])
            edge = np.r_[edge, edge[:, ::-1]] * box
            for deg in TURNS:
                a = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])  # where the fingers point, and to their side
                e = np.array([-a[1], a[0]])
                through = np.min([(box[o] - np.sign(a[o]) * spots[:, o]) / max(abs(a[o]), 1e-3) for o in (0, 1)], axis=0)[:, None]  # to its far side
                p, short = np.r_[spots + a * np.minimum(through, SHORT), spots + a * np.minimum(through + PAST, DEEP), spots + a * through], np.repeat([4., 0, 0], len(spots))
                fit = np.r_[through[:, 0] > SHORT, np.ones(len(spots), bool), through[:, 0] < 26]
                p, short = p[fit], short[fit]
                pads = (p[:, None] - a * np.repeat(np.arange(1, 30, 4), 3)[:, None] + e * np.tile([-6, 0, 6], 8)[:, None])
                on = (np.abs(pads) <= box + .1).all(2)
                many = on.sum(1)
                middle = (pads * on[..., None]).sum(1) / np.maximum(many, 1)[:, None]
                back, side = (p[:, None] - edge) @ a, np.abs((edge - p[:, None]) @ e)
                for n in np.flatnonzero((many >= 4) & ~((back > PALM) & (side < 45)).any(1)):
                    P, A = np.zeros(3), np.zeros(3)
                    P[[i, j]], A[[i, j]] = p[n], a
                    for s in (1, -1):
                        C = s * np.eye(3)[k]
                        turn.append(np.c_[C, np.cross(-A, C), -A])
                        at.append(P)
                        cost.append(1.5 * np.hypot(*middle[n]) / max(*box, 12) + .15 * max(0, 9 - many[n]) + .4 * max(0, 2 * self.half[k] - WIDE) + short[n])
                        wide.append(2 * self.half[k])
        self.turn, self.at, self.cost, self.wide = np.array(turn).reshape(-1, 3, 3), np.array(at).reshape(-1, 3), np.array(cost), np.array(wide)

    def __getitem__(self, some):
        few = object.__new__(Grips)
        few.half, few.round, few.astray = self.half, self.round, self.astray
        few.turn, few.at, few.cost, few.wide = self.turn[some], self.at[some], self.cost[some], self.wide[some]
        return few

    def __len__(self):
        return len(self.cost)

    def where(self, face, x, y, turn, floor=0., lean=0, askew=12., take=False):
        """Where each of them has the hand (rows) with the thing resting like that at these places, turned like that (columns, all as long). lean: held that much more upright than it will lie,
        with its lowest edge on the desk. askew: how far a level hand may point past the thing (deg): it only points straight out from the base. take: to
        take it there, else to leave it there: then what stands mustn't lean. Returns its pose and what that costs, which is
        not a number if it can't be."""
        k, R = face[0], rest(face)
        A, p, high = R @ self.turn, self.at @ R.T, self.half[k]
        if lean:
            side = np.cross(UP, -A[:, :, 2])
            flat = np.linalg.norm(side, axis=1)
            n, a = side / np.maximum(flat, 1e-6)[:, None], np.radians(lean)
            K = np.zeros((len(self), 3, 3))
            K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -n[:, 2], n[:, 1], n[:, 2], -n[:, 0], -n[:, 1], n[:, 0]
            M = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
            T = M @ R
            low = -np.sign(T[:, 2]) * self.half  # the corner that it stands on, and falls flat about
            A, p, high = M @ A, np.einsum("nij,nj->ni", M, p), (np.abs(T)[:, 2] * self.half).sum(1)
            p[:, :2] -= (np.einsum("nij,nj->ni", T, low) - low @ R.T)[:, :2]
        tilt = np.degrees(np.arccos(np.clip(A[:, 2, 2], -1, 1)))
        shut, points = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0])), np.degrees(np.arctan2(-A[:, 1, 2], -A[:, 0, 2]))
        level = tilt > 4
        ok = (np.abs(A[:, 2, 0]) < .1) & (tilt < 91) & (~level | (np.abs(turned(points - shut - 90)) < 2)) & (not lean or flat > .2)
        x, y, turn = np.broadcast_arrays(np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(turn))
        if self.round and k == 0:  # which way round it stands doesn't matter, so it is the way that the level hand points
            turn = np.where(level[:, None], np.degrees(np.arctan2(y, x)) - points[:, None], turn)
        c, s, p = np.cos(np.radians(turn)), np.sin(np.radians(turn)), p[:, :, None]
        X, Y, Z = x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1], np.broadcast_to((high + p[:, 2, 0] + floor)[:, None], (len(self), len(x)))
        way = np.degrees(np.arctan2(Y, X))
        roll = turned(shut[:, None] + turn - way)
        roll = np.where(roll < -133, roll + 360, roll)
        past, tilt, roll, off = np.abs(roll + 90) * level[:, None], np.broadcast_to(tilt[:, None], X.shape), np.where(level[:, None], -90., roll), np.full(X.shape, np.nan)
        can = ok[:, None] & (past <= askew) & (Z > floor - 1)
        off[can] = gets_to(*aimed(X[can], Y[can], tilt[can], k > 0, self.astray), Z[can] - floor, tilt[can], roll[can])
        slack = 5 * (k == 0 and not take) * (self.wide < 18)[:, None]  # by its thin sides it hangs askew between the jaws, which aren't parallel then
        slack = slack + take * (tilt < 45) * (Z - floor > 2) * (Z - floor < 14)
        if take and k == 0:  # the list has what stands some mm too near or too far out. So better reach well past its middle, or close in that direction
            deep = np.abs(self.half[1] * np.cos(np.radians(turn - way))) + np.abs(self.half[2] * np.sin(np.radians(turn - way))) + np.hypot(X, Y) - np.hypot(x, y) + 5 * np.cos(np.radians(tilt))
            slack = slack + .5 * np.maximum(0, 14 - deep) * (level[:, None] | (np.abs(np.cos(np.radians(roll))) < .7))
        cost = self.cost[:, None] + slack + .1 * off + .15 * past + np.where(tilt < 4, .02 * np.abs(roll + 50), np.where(tilt > 85, .5, 1.5 + 1.5 * (take and self.half[k] < 15)))
        return Pose(X, Y, Z, tilt, roll), np.where(take | (k > 0) | (off < 4), cost, np.nan)


grips = lru_cache(8)(Grips)  # working them out takes longer than all the rest


def shaky(half, face):
    """What it costs that a thing may tip over as it is let go of with that face up (s)."""
    k = face[0]
    deg = np.degrees(np.arctan2(min(half[o] for o in range(3) if o != k), half[k]))
    return 6 if deg < 12 else 3 if deg < 20 else 1 if deg < 35 else 0


def pushed(half, face, x, y, turn, push, astray=0.):
    """How a thing lies that stood there and was pushed over: (face, x, y, turn, how far from square it stood to that (deg), how broad it is for its height). The list has what stands and what
    lies there some mm apart, see aimed()."""
    way = np.degrees(np.arctan2(y, x)) + 180 * (push > 0)
    R, to = rest(face, turn), np.array([np.cos(np.radians(way)), np.sin(np.radians(way)), 0])
    k = max((1, 2), key=lambda k: abs(R[:, k] @ to))
    down, off = R[:, k] @ to, half[k] + half[0]
    p = aimed(x, y, 0, astray=astray) + hangs(x, y, 0, astray) + off * to[:2]
    p -= hangs(*p, 0, astray)
    return (k, -1 if down > 0 else 1), *p, turned(way + 180 * (face[1] < 0)), np.degrees(np.arccos(min(1, abs(down)))), half[k] / half[0]


def least(cost, axis):
    """Like nanargmin and nanmin, but where all of them can't be the least is infinite."""
    c = np.where(np.isnan(cost), np.inf, cost)
    n = c.argmin(axis)
    return n, np.take_along_axis(c, np.expand_dims(n, axis), axis).squeeze(axis)


def ways(size, face, turn, at, faces, to, heading=None, either=False, spots=(), round_=False, floor=0., rough=0., fits=None, falls=None, astray=0., most=3, many=30):
    """The ways that lead there, as lists of Steps, those with the fewest first and among them the quickest. face, turn, at: how it rests now. faces: which may be up in the end. to: where that
    shall be. heading: where its x points then, or its y if it stands, None if that doesn't matter. either: or just the other way round. spots: places on the desk where it may be put down in
    between. floor: how high over the desk it goes, if on top of something. rough: how high that is on which it lies now. fits(x, y, z, tilt, way the jaws close, wide): whether the
    fingers have room there. falls(x, y, from x, from y): whether a thing can fall there. astray: see
    record.py."""
    all_, half = grips(tuple(size), round_, astray), np.array(size, float) / 2
    lies = lambda f: (2, 1) if round_ and f[0] else f

    def over(f, x, y, w):
        """What pushing it over brings if it stands like that: (Step, what that costs)."""
        for push in (1, -1) if not f[0] else ():
            g, a, b, t, askew, broad = pushed(half, f, x, y, w, push, astray)
            if broad < SQUAT and (round_ or askew < 15) and np.hypot(x, y) < 372 and np.hypot(a, b) > 120 and (falls is None or falls(a, b, x, y)):
                yield Step(None, None, 0, 0., lies(g), float(a), float(b), float(t), push), PUSH + 4 * round_
    there = lambda s: s.face in map(lies, faces) and np.hypot(s.x - to[0], s.y - to[1]) < 15 and (heading is None or abs(turned(s.turn - heading)) < 15 or either and abs(turned(s.turn - heading + 180)) < 15)
    if not floor:
        for s, _ in over(face, *at, turn):
            if there(s):
                yield [s]
    if not len(all_):
        return
    now, cost0 = all_.where(face, *at, turn + (TURNS if round_ and not face[0] else 0), rough, askew=12 if half[face[0]] > 15 else 40, take=True)  # what lies flat turns as the jaws close
    n, best = least(cost0, 1)
    now, cost0 = Pose(*(np.take_along_axis(v, n[:, None], 1) for v in now)), np.where(np.isfinite(best), best, np.nan)[:, None]
    if fits is not None:
        for n in np.flatnonzero(~np.isnan(cost0[:, 0])):
            if not fits(now.x[n, 0], now.y[n, 0], now.z[n, 0], now.tilt[n, 0], np.degrees(np.arctan2(now.y[n, 0], now.x[n, 0])) + now.roll[n, 0], all_.wide[n]):
                cost0[n] = np.nan
    can = np.flatnonzero(~np.isnan(cost0[:, 0]))
    mine, first = all_[can], cost0[can, 0]
    askew = np.where(now.tilt[can, 0] < 45, gets_to(now.x[can, 0], now.y[can, 0], now.z[can, 0] - rough, now.tilt[can, 0], now.roll[can, 0]), 0)  # by that much what it takes leans when it stands it up again: a level hand makes up for it
    if not len(mine):
        return
    if round_:  # the side of it that is up doesn't matter
        faces = [f for k, up in faces for f in ([(2, 1), (2, -1)] if k else [(k, up)])]
    faces = [*dict.fromkeys(faces)]
    base = np.degrees(np.arctan2(to[1], to[0]))

    def ends(grips):
        """Where they can leave it in the end: (cost, which grip, pose, lean, face, turn)."""
        for f in faces:
            w = base + TURNS if heading is None else np.array([heading, heading + 180.] if either else [float(heading)])
            for lean in (0, 15, 30) if f[0] else (0,):
                pose, cost = grips.where(f, np.full(len(w), to[0]), np.full(len(w), to[1]), w, floor, lean, 3 if heading is None else 12)
                if grips is mine and not f[0]:
                    cost = cost + np.where(pose.tilt < 45, askew[:, None], 0)
                yield f, lean, w, pose, cost + shaky(half, f) + .08 * lean

    def step(take, n, put, m, k, lean, wide, f, x, y, w):
        pose = lambda p, m, k: Pose(*(float(v[m, k]) for v in p))
        return Step(pose(take, *n), pose(put, m, k), lean, float(wide), (2, 1) if round_ and f[0] else f, float(x), float(y), float(turned(w)))

    found = []
    for f, lean, w, pose, cost in ends(mine):
        for m, k in zip(*np.nonzero(~np.isnan(cost))):
            found.append((first[m] + cost[m, k], lambda m=m, k=k, f=f, lean=lean, w=w, pose=pose: [step(now, (can[m], 0), pose, m, k, lean, mine.wide[m], f, *to, w[k])]))
    found.sort(key=lambda way: way[0])
    for _, way in found[:many]:
        yield way()
    if most < 2 or not spots:
        return

    # stand it up and push it over, or push over what stands: that turns it round without another grip. If it doesn't lie where it shall then, or not the right way round, it is taken once more
    rolling = [s for s, _ in over(face, *at, turn)] if not floor else []
    tips = [(1.5, [s], s) for s in rolling]
    if not floor and half[0] > max(half[1], half[2]):
        way, r, near = np.array(to, float) / np.hypot(*to), np.hypot(*to), [*spots]
        for k, push in product((1, 2), (1, -1)):  # where it has to stand to come down there
            p = np.array(to, float) + push * (half[0] + half[k]) * way
            for _ in range(2):
                p += to - np.array(pushed(half, (0, 1), *p, np.degrees(np.arctan2(p[1], p[0])) + 90 * (k == 2), push, astray)[1:3])
            if 280 < np.hypot(*p) < 370:
                near.append(tuple(map(float, p)))
        s = np.array([(x, y, np.degrees(np.arctan2(y, x)) + t) for x, y in near for t in (0, 90, 180, 270)]).T
        for f in ((0, 1), (0, -1)):
            pose, cost = mine.where(f, *s, askew=6)
            n, c = least(cost + first[:, None], 0)
            for k in np.flatnonzero(np.isfinite(c)):
                for last, more in over(f, *s[:, k]):
                    tips.append((STEP + c[k] + 2 + more, [lambda k=k, f=f, pose=pose, n=n, s=s: step(now, (can[n[k]], 0), pose, n[k], k, 0, mine.wide[n[k]], f, *s[:, k]), last], last))
    made = lambda way: [s() if callable(s) else s for s in way]
    tips = sorted(((cost + (STEP + .01 * np.hypot(s.x - to[0], s.y - to[1])) * (not there(s)), way, s) for cost, way, s in tips if s.face in map(lies, faces)), key=lambda way: way[0])
    for _, way, s in tips[:2 * many]:
        if there(s):
            yield made(way)
            continue
        tilts = set()
        for again, in ways(size, s.face, s.turn, (s.x, s.y), faces, to, heading, either, (), round_, floor, astray=astray, most=1):
            if again.take and (again.take.tilt, again.put.tilt) not in tilts and len(tilts) < 3:
                tilts.add((again.take.tilt, again.put.tilt))
                yield [*made(way), again]

    # the last grip has to reach both that and the place in between
    last = [(f, lean, w, pose, cost) for f, lean, w, pose, cost in ends(all_)]
    k_best, c_best = zip(*(least(cost, 1) for *_, cost in last))
    c_best = np.array(c_best)
    end, out = c_best.argmin(0), c_best.min(0)  # for each grip: which of them, and what that costs
    good = np.flatnonzero(np.isfinite(out))
    theirs = all_[good]
    if not len(theirs):
        return
    states = []
    for f in FACES:
        if round_ and f in FACES[1:4]:
            continue
        s = np.array([(x, y, np.degrees(np.arctan2(y, x)) + t) for x, y in spots for t in TURNS]).T
        near = shaky(half, f) + .01 * (np.hypot(s[0] - at[0], s[1] - at[1]) + np.hypot(s[0] - to[0], s[1] - to[1]))
        put, cost1 = mine.where(f, *s, askew=3)
        if not f[0]:
            cost1 = cost1 + np.where(put.tilt < 45, askew[:, None], 0)
        take, cost2 = theirs.where(f, *s, take=True)
        states.append((f, s, put, take, cost1 + first[:, None], cost2 + out[good][:, None], near))
    found = []
    for f, s, put, take, cost1, cost2, near in states:
        (n1, c1), (n2, c2) = least(cost1, 0), least(cost2, 0)
        for k in np.flatnonzero(np.isfinite(c1 + c2)):
            def way(k=k, f=f, s=s, put=put, take=take, n1=n1, n2=n2):
                g = good[n2[k]]
                f2, lean, w, pose, _ = last[end[g]]
                q = k_best[end[g]][g]
                return [step(now, (can[n1[k]], 0), put, n1[k], k, 0, mine.wide[n1[k]], f, *s[:, k]), step(take, (n2[k], k), pose, g, q, lean, all_.wide[g], f2, *to, w[q])]
            found.append((c1[k] + c2[k] + near[k], way))
    found.sort(key=lambda way: way[0])
    for _, way in found[:many]:
        yield way()
    if most < 3:
        return

    # and with two places in between: any grip that reaches one that the first can leave it at, and one that the last can take it from
    before, after = [], []
    for f, s, put, take, cost1, cost2, near in states:
        pose, cost = all_.where(f, *s)
        (n1, c1), (n2, c2) = least(cost1, 0), least(cost2, 0)
        (k1, a), (k2, b) = least(cost + c1 + near, 1), least(cost + c2 + near, 1)
        before.append((k1, a, n1, pose)), after.append((k2, b, n2, pose))
    a, b = np.array([v[1] for v in before]), np.array([v[1] for v in after])
    total = a.min(0) + b.min(0)
    for g in np.argsort(total)[:many]:
        if not np.isfinite(total[g]):
            return
        i, j = a[:, g].argmin(), b[:, g].argmin()
        (f, s, put, _, _, _, _), (h, r, _, take, _, _, _) = states[i], states[j]
        (k1, _, n1, pose1), (k2, _, n2, pose2) = before[i], after[j]
        p, q = k1[g], k2[g]
        e = good[n2[q]]
        f2, lean, w, pose, _ = last[end[e]]
        z = k_best[end[e]][e]
        yield [step(now, (can[n1[p]], 0), put, n1[p], p, 0, mine.wide[n1[p]], f, *s[:, p]), step(pose1, (g, p), pose2, g, q, 0, all_.wide[g], h, *r[:, q]),
               step(take, (n2[q], q), pose, e, z, lean, all_.wide[e], f2, *to, w[z])]
