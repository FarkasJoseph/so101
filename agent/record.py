"""What lies on the desk, as far as the arm knows: one numbered list, for all that think and all that act. Each look puts it right, and each move says what it has
changed. draw() puts it on top of a picture, so that whoever sees that also sees where the arm is wrong.

Places are mm in the arm's work frame: x ahead of its base, y to its left. turn: the direction of a thing's long side, deg from x towards y, from its foot to its top end if
that is known. What stands has its top up, unless "top" says "down". What the jaws have closed on moves with the hand: "inhand" says how it sits there, see takes().
"""
import collections

import cv2
import numpy as np

import plain
from eyes import level

OPEN = {"cup", "mug", "glass", "bowl", "jar", "pot", "tin", "tray"}  # what others can lie in
NEAR = 40  # mm: what a look finds no further from where one lay is that one
CLEAR = .25  # so much better has one way to rest to fit an outline than the other, to count: nothing stands up by itself. Where something is known to stand a fifth of that will do
YELLOW, GREEN = (0, 235, 255), (90, 255, 90)


class Known(dict):
    """A thing as the list has it. What that doesn't say is None."""
    def __missing__(self, what):
        return None


class Things(dict):
    """The list: {number: a Known}."""
    def __setitem__(self, n, thing):
        super().__setitem__(n, thing if type(thing) is Known else Known(thing))


FOOT = .27  # how far from its middle line the wall of a cup is at its foot, by how wide its rim is: measured on the real one


def apart(a, b):
    return float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))


def box(t, more=0):
    """The rectangle that it covers on the desk, as cv2 has them. What stands covers only its foot."""
    long, wide = (t["wide"], t["high"]) if t.get("stands") else (t["long"], t["wide"])
    return (float(t["x"]), float(t["y"])), (float(long + more), float(wide + more)), float(t["turn"])


def block(t, high):
    """The same with its height, for Around.near(): (x, y, z of its foot, turn, long, wide, high, is it round). high: the desk's height there."""
    size = (t["wide"], t["wide"], t["high"], True) if t.get("open") else (t["wide"], t["high"], t["long"], bool(t.get("hollow"))) if t.get("stands") else (t["long"], t["wide"], t["high"], False)
    return t["x"], t["y"], high + t.get("foot", 0), t["turn"], *size


def solid(t):
    """How a thing is turned, as a matrix whose first column points from its foot to its top end and whose third is its high side if it lies, and how far its middle is over the desk."""
    a = np.radians(t["turn"])
    turn, up = np.array([(np.cos(a), -np.sin(a), 0), (np.sin(a), np.cos(a), 0), (0, 0, 1)]), -1 if t.get("top") == "down" else 1
    if t.get("tipped"):  # it lies on its wall, and that is wider at its open end
        b = np.arctan2((.5 - FOOT) * t["wide"], t["long"])
        return turn @ np.array([(np.cos(b), 0, -np.sin(b)), (0, 1, 0), (np.sin(b), 0, np.cos(b))]), wall(t, 0) * np.cos(b)
    return (turn @ np.c_[(0, 0, up), (1, 0, 0), (0, up, 0)], t["long"] / 2) if t.get("stands") else (turn, t["high"] / 2)


def wall(t, along):
    """How far from its middle line the wall of something open like a cup is, so many mm from its middle towards its open end."""
    return t["wide"] * ((.5 + FOOT) / 2 + (.5 - FOOT) * along / t["long"])


def rested(t, way=None):
    """Something open, like a cup, rests differently now: on its foot, "down": upside down, on its open end, or on its side, with that pointing this way (deg)."""
    tall, wide = (t["high"], t["wide"]) if t.get("open") else (t["long"], t["wide"])
    for k in ("stands", "top", "hollow"):
        t.pop(k, None)
    if way is None:
        return t.update(open=True, tipped=False, turn=0., long=wide, high=tall)
    t.update(open=False, tipped=way != "down", turn=0. if way == "down" else float(way), long=tall, high=wide, holds=0, shows=[], **dict(stands=True, top="down", hollow=True) if way == "down" else {})


def rings(t):
    """The foot and the rim of something like that, also if it has fallen over, as points around its middle over the desk (mm)."""
    (turn, up), a = solid(t), np.linspace(0, 2 * np.pi, 24, endpoint=False)
    if not t.get("tipped") and not t.get("hollow"):
        return [np.c_[r * np.cos(a), r * np.sin(a), np.full(24, z)] for r, z in ((FOOT * t["wide"], 0), (t["wide"] / 2, t["high"]))]
    return [np.c_[np.full(24, k), wall(t, k) * np.cos(a), wall(t, k) * np.sin(a)] @ turn.T + [0, 0, up] for k in (-t["long"] / 2, t["long"] / 2)]


def top(t):
    """How high over the desk something lies that lies on that."""
    return t.get("foot", 0) + t["long" if t.get("stands") else "high"]


TELLS = 2.  # mm, of length and width together: by so much better must an outline fit one height than the other for a look to tell (a layer of 25 mm makes about 5)


def raised(f, eye, foot):
    """What a look shows, if it rests that many mm over the desk: up there it seems to be further from the camera than it is, and larger."""
    part = foot / eye.at[2]
    return f | dict(x=f["x"] + (eye.at[0] - f["x"]) * part, y=f["y"] + (eye.at[1] - f["y"]) * part, long=f["long"] * (1 - part), wide=f["wide"] * (1 - part))


def edge(t):
    """Its outline as one sees it from above, (x, y, z) mm: around its top."""
    if t.get("tipped") or t.get("hollow"):  # around its foot, and then around its rim
        return np.concatenate([ring[np.r_[:24, 0]] for ring in rings(t)]) + [t["x"], t["y"], 0]
    if t.get("open"):
        a = np.linspace(0, 2 * np.pi, 30)
        return np.c_[t["x"] + t["wide"] / 2 * np.cos(a), t["y"] + t["wide"] / 2 * np.sin(a), np.full(30, t["high"])]
    return np.c_[cv2.boxPoints(box(t)), np.full(4, t["long"] if t.get("stands") else t["high"])]


def across(t, x, y):
    """Does that thing lie over this place?"""
    a, (dx, dy) = np.radians(t["turn"]), (x - t["x"], y - t["y"])
    return abs(dx * np.cos(a) + dy * np.sin(a)) < t["long"] / 2 + 5 and abs(dy * np.cos(a) - dx * np.sin(a)) < t["wide"] / 2 + 2


def covers(eye, places, long, wide, high):
    """The part of the picture (pixels) that a box covers which rests there, for each of these places, (x, y, turn). Many at once take hardly longer than one."""
    x, y, turn = np.asarray(places, float).T[..., None]
    (i, j), a, low = np.array([(-1, -1, 1, 1) * 2, (-1, 1, 1, -1) * 2]) / 2, np.radians(turn), level(eye.desk, x, y)
    corners = x + i * long * np.cos(a) - j * wide * np.sin(a), y + i * long * np.sin(a) + j * wide * np.cos(a), low + high * (np.arange(8) > 3)
    return [cv2.convexHull(c) for c in np.float32(eye.pixel(np.stack(corners, -1)))]


def shows(eye, place, *box):
    """How much of a box that rests there is in the picture, 0 to 1."""
    shape, = covers(eye, [place], *box)
    return cv2.intersectConvexConvex(shape, np.float32([(0, 0), (eye.size[0], 0), eye.size, (0, eye.size[1])]))[0] / max(cv2.contourArea(shape), 1)


def seen(t, eye):
    """The part of a picture from there (pixels) that something on the list covers, or None if it isn't in front of that camera."""
    if (np.array([t["x"], t["y"], 0]) - eye.at) @ eye.R[:, 2] < 100:
        return None
    with np.errstate(invalid="ignore"):
        p, = covers(eye, [(t["x"], t["y"], t["turn"])], *((t["wide"], t["high"], t["long"]) if t.get("stands") else (t["long"], t["wide"], t["high"])))
    return None if np.isnan(p).any() else np.int32(p)


def rests(f, others, eye):
    """How a thing of that size can rest there, by its outline f: {"flat" or "end": (how well such a box covers just that outline, 0 to 1, x, y, turn)}. What of the box would be on
    the outlines of others doesn't count: they may hide it."""
    high, wide, long = sorted(f.get("size") or (f["high"], f["wide"], f["long"]))
    line, frame = cv2.convexHull(np.float32(f["outline"])), np.float32([(0, 0), (eye.size[0], 0), eye.size, (0, eye.size[1])])
    middle, area, out = line.reshape(-1, 2).mean(0), cv2.contourArea(line), {}
    far = 1.5 * np.ptp(covers(eye, [(*eye.place(middle), 45)], long, wide, long)[0], (0, 1)).max()  # what is further off than such a box is long can't hide any of it
    near = lambda o: (o.min((0, 1)) < line.max((0, 1)) + far).all() and (o.max((0, 1)) > line.min((0, 1)) - far).all()
    others = [(o, cv2.intersectConvexConvex(line, o)[0]) for o in (cv2.convexHull(np.float32(o["outline"])) for o in others if o is not f) if near(o)]

    def fit(shape):
        """Shared by both / covered by either."""
        shape = cv2.intersectConvexConvex(shape, frame)[1]
        if shape is None or len(shape) < 3:
            return 0
        both, all_of_it = cv2.intersectConvexConvex(line, shape)[0], cv2.contourArea(shape)
        hidden = min(sum(max(cv2.intersectConvexConvex(shape, o)[0] - shared, 0) for o, shared in others), all_of_it - both)
        return both / max(area + all_of_it - both - hidden, 1) - .15 * hidden / max(all_of_it, 1)
    for way, box in dict(flat=(long, wide, high), end=(wide, high, long)).items():
        x, y = eye.place(middle, box[2] / 2)
        best_of = lambda places: max((fit(shape), *p) for shape, p in zip(covers(eye, places, *box), places))
        ends = [(0, 0)] + [(k * long / 4 * np.cos(a), k * long / 4 * np.sin(a)) for a in np.radians(range(0, 180, 30)) for k in (-1, 1)] * bool(others and way == "flat")  # it may stick out from under another
        best = best_of([(x + i, y + j, turn) for i, j in ends for turn in range(-90, 90, 30)])
        for step, deg in ((12, 15), (5, 8), (2, 4), (1, 2)):
            while (better := best_of([(x + i, y + j, t + k) for _, x, y, t in [best] for i, j, k in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, deg), (0, 0, -deg))]))[0] > best[0] + 1e-4:
                best = better
        out[way] = tuple(map(float, best))
    return out


def erect(f, eye):
    """If a thing of unknown size stands: where its foot is and how wide and tall it is, by its outline f. It hides a strip of the desk then, that points away from the camera."""
    p = eye.place(np.float32(f["outline"])) - eye.at[:2]
    away = p.mean(0) / max(np.hypot(*p.mean(0)), 1)
    far, beside = p @ away, p @ [-away[1], away[0]]
    foot = beside[far < far.min() + .4 * np.ptp(far)]
    wide = float(np.ptp(foot))
    x, y = eye.at[:2] + (far.min() + wide / 2) * away + (foot.min() + foot.max()) / 2 * np.array([-away[1], away[0]])
    return dict(end=(float(x), float(y), float(np.degrees(np.arctan2(*away[::-1])) + 90)), tall=(wide, wide, float(eye.at[2] * (1 - (far.min() + wide) / far.max()))))


def upright(f):
    """What changes about a thing that was seen like that if it stands."""
    high, wide, long = sorted(f.get("size") or f.get("tall") or (f["high"], f["wide"], f["long"]))
    x, y, turn = f.get("end") or (f["x"], f["y"], f["turn"] + 90)
    return dict(x=x, y=y, turn=turn, long=long, wide=wide, high=high, stands=True)


def spots(t, camera):
    """Places on the desk that can't be seen bare from there while it is where it was: its middle, and if it stands some more around its foot and behind it."""
    at = np.array([t["x"], t["y"]])
    if not t.get("stands"):
        return [at]
    away, a = at - camera[:2], np.radians(t["turn"])
    return [at + i * t["wide"] / 3 * np.array([np.cos(a), np.sin(a)]) + j * away / max(np.hypot(*away), 40) for i in (-1, 0, 1) for j in (0, 5, 12)]


def hides(t, camera):
    """The part of the desk that a camera at that place can't see for what stands there: its foot, and what lies behind it. 12 mm more all around, for the list is that far off now and then."""
    foot = cv2.boxPoints(box(dict(x=t["x"], y=t["y"], turn=t["turn"], long=t["wide"], wide=t["high"]), 24))
    return cv2.convexHull(np.float32([*foot, *foot + (foot - camera[:2]) * t["long"] / max(camera[2] - t["long"], 1)]))


class Desk:
    def __init__(self):
        self.things, self.held, self.n = Things(), [], 0  # held: what it has in its jaws, as it lay before
        self.ever = {}  # all that has ever been in there, as it was when the last program began
        self.gone = []  # what they have just let go of, as it is now, of what they had in held
        self.sides = -180, 180  # how far round to its right and to its left the arm's base turns (deg)
        self.went = collections.deque(maxlen=8)  # how much further out than the hand thought the last things stand that it has set down (mm), by the first look at them
        self.tries = []  # what the moves have measured about themselves since the last answer. It goes in the log, for them to learn from

    def astray(self):
        """How much further out than the hand thinks things come to stand (mm). Below 0: nearer. The arm hangs a little in its joints, and its servos don't feel that."""
        return float(np.median(self.went or [0]))

    def add(self, thing, again=False):
        """Returns its number. again: if one of that name has just been taken off the list, it is that one, put right: it keeps its number."""
        n = next((n for n, t in reversed(self.ever.items()) if n not in self.things and t.get("name") == thing["name"]), None) if again and thing.get("name") else None
        if n is None:
            self.n = n = self.n + 1
        self.ever.pop(n, None)
        self.things[n] = self.ever[n] = thing
        return n

    def settle(self, n, views, reach, told):
        """Where number n is, which is open like a cup, and whether it stands, has fallen over or is upside down, by what stands out from the empty scene: see plain.py. The list knows it roughly. told: somebody has just said
        whether it stands, so only what is clear counts against that. Returns whether it could be told."""
        t = self.things[n]
        was, more, at = "lies" if t.get("tipped") else "down" if t.get("hollow") else "up", .3 if told else .05, (t["x"], t["y"], t["turn"])

        def lines(how):
            def of(way):
                rested(o := {**t}, way if how == "lies" else "down" if how == "down" else None)
                return rings(o)
            return of
        ways = "lies", "up", "down"
        turns = [at[2] + off for off in range(-45, 46, 15)] if told and was == "lies" else range(-180, 180, 15)  # its foot and its open end look alike, and somebody has said which is which
        shapes = [(lines(how), turns if how == "lies" else (0,), at if how != "lies" or was == "lies" else None) for how in ways]
        fits = plain.fits(views, shapes, at[:2], reach)
        found = [(got[0] + more * (how == was), how, got) for how, got in zip(ways, fits) if got and got[0] > 0]
        if not found:
            return False
        _, how, (sure, x, y, way) = max(found)
        if sure < CLEAR and (how != was or how == "up"):  # with others around it one shape fits about as badly as the next. And of one that stands its rim says better where
            return False
        if how != was and how != max((got[0] if got else -1, way) for got, way in zip(plain.fits(views[:1], shapes, at[:2], reach), ways))[1]:  # what stands behind it for the camera at the side made one that stands look as if it didn't
            return False
        if how != was or how == "lies":
            rested(t, (way + 180) % 360 - 180 if how == "lies" else "down" if how == "down" else None)
        t.update(x=x, y=y)
        return True

    def under(self, x, y, but=None):
        """What something lies on that is put down there: (its number, how high that is over the desk). (None, 0): on the desk itself."""
        there = [(top(t), n) for n, t in self.things.items() if t is not but and not t.get("open") and not t.get("inhand") and cv2.pointPolygonTest(cv2.boxPoints(box(t)), (float(x), float(y)), False) >= 0]
        return max(there)[::-1] if there else (None, 0)

    def below(self, n):
        """The numbers of all that it lies on, from the top down."""
        out = []
        while (n := self.things.get(n, {}).get("on")) is not None and n not in out:
            out.append(n)
        return out

    def takes(self, p, R, high, wide):
        """The jaws have closed around the place p (mm), with the gripper turned like that, and something is `wide` mm between them. What lies or stands there goes where the hand goes
        from now on. high: the desk's height there."""
        near, below = {}, {t.get("on") for t in self.things.values()}  # what something lies on stays where it is
        for n, t in self.things.items():
            if n in below:
                continue
            if not t.get("open") and not t.get("stands") and p[2] - high > top(t) + 12 and across(t, *p[:2]):  # it can only have hold of that so high up if it stands
                t.update(upright(t) | dict(x=float(p[0]), y=float(p[1])))
                t["long"] = max(t["long"], float(p[2] - high) + 10)
            if not t.get("open"):
                turn, up = solid(t)
                middle = np.array([t["x"], t["y"], high + t.get("foot", 0) + up])
                off = (np.abs(turn.T @ (p - middle)) - [t["long"] / 2, t["wide"] / 2, t["high"] / 2]).max()
                if off < 14:
                    near[n] = off, middle, turn
        near = {n: v for n, v in near.items() if v[0] < 3 or v[0] == min(v[0] for v in near.values())}
        shift = np.mean([R.T @ (middle - p) for _, middle, _ in near.values()], axis=0) * [1, 0, 0] if near else 0  # as they close, the fingers bring it in between them
        if len(near) == 1 and not self.things[min(near)].get("tipped"):  # and turn it until two of its sides lie flat against them: those that are as far apart as the jaws read
            (n, (off, middle, turn)), = near.items()
            t = self.things[n]
            sides = {1: t["wide"], 2: t["high"]} if t.get("stands") else {0: t["long"], 1: t["wide"]}
            k = min(sides, key=lambda k: abs(sides[k] - wide) - 4 * abs(turn[:, k] @ R[:, 0]))
            to = R[:, 0] * [1, 1, 0] * (1 if turn[:, k] @ R[:, 0] >= 0 else -1)
            a = np.arctan2(turn[0, k] * to[1] - turn[1, k] * to[0], turn[:2, k] @ to[:2])
            near[n] = off, middle, np.array([(np.cos(a), -np.sin(a), 0), (np.sin(a), np.cos(a), 0), (0, 0, 1)]) @ turn
        for n, (_, middle, turn) in near.items():
            self.things[n]["inhand"] = (R.T @ (middle - p) - shift).tolist(), (R.T @ turn).tolist()
            self.things[n].pop("on", None), self.things[n].pop("foot", None)

    def between(self, p, R, high, wide):
        """What the open jaws have between them there: its number, and whether that is only the wall of something hollow. p: where the finger that stays is, wide: how far off the other one."""
        for n, t in self.things.items():
            if t.get("inhand"):
                continue
            tips = p + np.arange(0, wide + 1, 2)[:, None] * R[:, 0]
            if t.get("open") or t.get("tipped"):
                (turn, up), tall = (solid(t), t["long"]) if t.get("tipped") else ((np.array([(0, 1, 0), (0, 0, 1), (1, 0, 0)]).T, t["high"] / 2), t["high"])
                along, *across = turn.T @ (tips - [t["x"], t["y"], high + up]).T
                inside = (np.hypot(*across) < wall(dict(wide=t["wide"], long=tall), along)) & (abs(along) < tall / 2 + 8)
                if inside.any():
                    return n, bool(inside[0] != inside[-1])
            else:
                turn, up = solid(t)
                if ((np.abs((tips - [t["x"], t["y"], high + t.get("foot", 0) + up]) @ turn) - [t["long"] / 2, t["wide"] / 2, t["high"] / 2]).max(1) < 3).any():
                    return n, False
        return None, False

    def pinches(self, p, R, high, wide):
        """The same for the wall of something that has fallen over, like a cup: too thin to be felt between the jaws. wide: how far open they were. Returns its number, None if there isn't one."""
        for n, t in self.things.items():
            if t.get("tipped"):
                turn, up = solid(t)
                middle = np.array([t["x"], t["y"], high + up])
                came = np.arange(0, wide + 1, 2)  # so far the one finger has come towards the other
                along, *across = turn.T @ (p + came[:, None] * R[:, 0] - middle).T
                off = abs(np.hypot(*across) - wall(t, along)) + 99 * (abs(along) > t["long"] / 2 + 8)
                if off.min() < 8:
                    t["inhand"] = (R.T @ (middle - p) - [came[off.argmin()], 0, 0]).tolist(), (R.T @ turn).tolist()
                    return n

    def leaves(self, p, R, high):
        """The jaws open there: so that is where it is now, and how it is turned. Returns what they let go of: things as in the list."""
        self.gone = [{k: v for k, v in t.items() if k not in ("rel", "off", "up")} for t in self.held if t.get("inhand")]
        gone = [t for t in self.things.values() if t.get("inhand")] + self.gone
        for t in gone:
            at, turn = [np.array(v) for v in t.pop("inhand")]
            (x, y, z), end = p + R @ at, R @ turn[:, 0]
            t.update(x=float(x), y=float(y), beside=[], whole=abs(end[2]) < .35 and z - high < 45)  # else it falls, and nobody knows how
            for k in ("stands", "top", "told", "seen", "end", "by_hand", "near"):
                t.pop(k, None)
            if t.get("tipped") or t.get("hollow"):
                rested(t, None if end[2] > .87 else "down" if end[2] < -.87 else np.degrees(np.arctan2(end[1], end[0])))
                t["whole"] = True
                continue
            if abs(end[2]) > .87 and z - high < t["long"] / 2 + 40:
                side, part = R @ turn[:, 1], 1 + self.astray() / max(np.hypot(x, y), 100)
                t.update(stands=True, whole=True, x=float(x * part), y=float(y * part), turn=float(np.degrees(np.arctan2(side[1], side[0]))), **dict(top="down") if end[2] < 0 else {})
            else:
                t.update(turn=float(np.degrees(np.arctan2(end[1], end[0]))))
            on, foot = self.under(t["x"], t["y"], t)
            if on is not None:
                t.update(on=on, foot=foot)
        for n in [n for n, t in self.things.items() if any(t is g for g in gone) and any(c.get("open") and apart(c, t) < c["wide"] / 2 for c in self.things.values())]:
            del self.things[n]  # it has gone in there
        return gone

    def inside(self, thing, eye):
        """The number of the open thing that it is in. In there it lies up to 5 cm over the desk, so it seems to be further from the camera than it is."""
        for n, cup in self.things.items():
            if cup.get("open") and thing is not cup:
                c, r = np.array([cup["x"], cup["y"]]), cup["wide"] / 2
                away, at = eye.place(eye.pixel([*c, 50])) - c, np.array([thing["x"], thing["y"]]) - c
                far = max(np.hypot(*away), 1)
                if -.7 * r < at @ away / far < far + .8 * r and abs(at[0] * away[1] - at[1] * away[0]) / far < .8 * r:
                    return n

    def saw(self, found, bare, eye):
        """found: what a look shows, as names.all_round() says it. bare(places): whether the desk is bare there, None if that can't be seen. eye: what looked."""
        cups, was = [f for f in found if f.get("open")], {}  # first, for what lies in them
        for _, n, i in sorted((apart(t, cup), n, i) for n, t in self.things.items() for i, cup in enumerate(cups) if t["name"] == cup["name"]):
            if n not in was.values() and i not in was:
                was[i] = n
        for n, t in [*self.things.items()]:
            if t.get("open") and n not in was.values() and any(t["name"] == cup["name"] for cup in cups) and (bare([(t["x"], t["y"])])[0] or any(apart(t, cup) < cup["wide"] / 2 for cup in cups)):
                del self.things[n]
        for i, cup in enumerate(cups):
            n = was.get(i) or self.add({})
            if self.things[n].get("tipped") or self.things[n].get("hollow"):  # its wall looks like a rim. So that it lies there only the mind can say
                continue
            if (said := self.things[n].get("told")) and apart(self.things[n], said) < NEAR < apart(cup, said):  # the mind has seen it there. A clear one is often taken for something else
                continue
            self.things[n] = {**self.things[n], **cup, "holds": 0, "shows": []}
        inside = {}
        for f in found:
            if not f.get("open") and (n := self.inside(f, eye)):
                inside[n], f["in"] = [*inside.get(n, []), f["name"] or "something"], n
        for n, seen in inside.items():
            self.things[n]["holds"] = max(self.things[n].get("holds", 0), len(seen))  # from some places it sees fewer of them
            self.things[n]["shows"] = max(self.things[n].get("shows", []), seen, key=len)
        found = [f for f in found if not f.get("open") and not f.get("in")]
        for t in self.things.values():
            if t.get("on") is not None and t["on"] not in self.things:  # nobody knows any more what is under it
                del t["on"], t["foot"]
        covered = {t.get("on") for t in self.things.values()}
        for n, t in [(n, t) for n, t in self.things.items() if t.get("on") is not None and n not in covered]:  # what lies on something still does, unless it is gone from there
            near = [(apart(t, up := raised(f, eye, t["foot"])), i, up, f) for i, f in enumerate(found) if f["name"] == t["name"] and f.get("on") is None]
            near = [(far, i, up, f) for far, i, up, f in near if far < 20 and up["long"] * up["wide"] > .6 * t["long"] * t["wide"]]  # not what shows of the one below
            if near:
                _, i, up, f = min(near, key=lambda n: n[0])
                fits = lambda o: abs(o["long"] - t["long"]) + abs(o["wide"] - t["wide"])  # from above a thing up there looks larger, by a tenth for each 25 mm at 25 cm
                found[i] = up | dict(on=t["on"], foot=t["foot"], lies=True, doubt=fits(up) + TELLS >= fits(f))  # doubt: by its size this may as well be the one below. A size never
                # removes anything: from 25 to 45 cm a mm of it is half a layer, so one that stands would go as often as one that has fallen
        found = [f for f in found if f.get("foot") or not any(apart(f, t) < t["long"] / 2 + 5 and f["long"] * f["wide"] < .8 * t["long"] * t["wide"] for n, t in self.things.items() if n in covered)]  # of those below only a sliver shows, and that says nothing new
        told = [t["told"] for t in self.things.values() if t.get("told") and apart(t, t["told"]) < NEAR]  # somebody has said how that one rests, so the same outline says nothing new
        found = [f if f.get("foot") else f | self.pose(f, found, eye) for f in found if not any(max(abs(t[k] - f[k]) for k in ("x", "y", "long")) < 10 for t in told)]
        known = {n: t for n, t in self.things.items() if not any(t.get(k) for k in ("open", "tipped", "hollow", "inhand"))}
        same = {}

        def went(t, f):
            """The only one of its kind that it knew, and it isn't where it lay any more: so it has been moved."""
            return f["name"] == t["name"] and sum(o["name"] == t["name"] for o in known.values()) == 1 and bare([(t["x"], t["y"])])[0]

        def far(t, f):
            """How far f is from where t was, or infinity if it can't be that one."""
            if f.get("stands") or not t.get("stands"):
                return apart(t, f)
            off = np.inf if f.get("lies") or not f.get("end") else np.hypot(f["end"][0] - t["x"], f["end"][1] - t["y"])  # as if it stood: from there that can't be told, or only a part of it shows
            return off if off < NEAR / 2 else np.inf
        for _, off, n, i in sorted((bool(t.get("stands")) != bool(f.get("stands")), (far(t, f) + 30 * (t["name"] != f["name"])) * (1 if t.get("by_hand") else 3), n, i)
                                   for n, t in known.items() for i, f in enumerate(found) if f.get("foot") == t.get("foot")):
            off /= 1 if known[n].get("by_hand") else 3  # what a look has shown before is at most some mm off, what the hand has just set down up to 2 cm
            if n not in same and i not in same.values() and (off < NEAR or off < np.inf and went(known[n], found[i])):
                same[n] = i
        for n, i in same.items():
            if known[n].get("stands") and not found[i].get("stands"):
                continue  # so it is still there, and that look says nothing better about it
            if known[n].get("well") and not found[i].get("well") and apart(known[n], found[i]) < NEAR / 2:
                continue  # it has been seen better, and nothing has come near it since
            if found[i]["whole"] or not known[n]["whole"]:
                if known[n].get("by_hand") and found[i].get("stands"):
                    self.went.append(np.hypot(found[i]["x"], found[i]["y"]) - known[n]["by_hand"])
                    self.tries.append(dict(move="stands there", name=known[n]["name"], far=known[n]["by_hand"], further=self.went[-1]))
                kept = {k: v for k, v in known[n].items() if k in ("parts", "size") and not found[i].get(k)}
                if known[n].get("top") and found[i].get("stands"):
                    kept["top"] = known[n]["top"]
                elif not known[n].get("stands") and not found[i].get("stands") and abs((known[n]["turn"] - found[i]["turn"] + 180) % 360 - 180) > 90:  # a look can't tell its two ends apart
                    kept["turn"] = found[i]["turn"] + 180
                self.things[n] = found[i] | kept
        tops = [n for n, t in known.items() if n in self.things and t.get("on") is not None and not any(o.get("on") == n for o in self.things.values())]
        for n in tops:  # nobody knows whether a top stands that the look has neither found up there nor on the desk, or found only with doubt. Nor what it was listed on,
            if n in same and not found[same[n]].get("doubt"):  # down to the thing the look found where the tower stands. Found up there without doubt: what it stands on is so
                while (n := self.things[n].get("on")) is not None and n in self.things:
                    self.things[n].pop("doubt", None)
                continue
            n, first = self.things[n].get("on") if n in same else n, n
            self.things[first]["doubt"] = True
            while n is not None and n in self.things and (n not in same or found[same[n]].get("on") is not None):
                self.things[n]["doubt"] = True
                n = self.things[n].get("on")
        lost = [(n, t, spot) for n, t in known.items() if n not in same and n in self.things for spot in spots(t, eye.at)]
        seen = {}
        for (n, t, _), is_bare in zip(lost, bare([spot for _, _, spot in lost]) if lost else []):
            seen.setdefault(n, []).append(is_bare)
        for n, got in seen.items():
            t = known[n]
            if t.get("by_word") and not any(f["name"] == t["name"] for f in found):  # the mind sees it, and the cameras never could
                continue
            fell = t.get("stands") and got.count(True) > len(got) / 2 and any(  # and one like it lies beside that place which wasn't there before
                i not in same.values() and f["name"] == t["name"] and f.get("lies") and apart(f, t) < t["long"] for i, f in enumerate(found))
            if fell or all(got) or False in got and any(f.get("lies" if t.get("stands") else "whole") and not f.get("stands") and not f.get("foot") and across(f, t["x"], t["y"]) for f in found):  # another one lies there now
                del self.things[n]
        up = [hides(t, eye.at) for t in self.things.values() if t.get("stands")]
        for i, f in enumerate(found):
            inner = cv2.boxPoints(((f["x"], f["y"]), (f["long"] * .7, f["wide"] * .7), f["turn"]))  # what stands looks as if it lay on the desk there, too
            if i not in same.values() and (f.get("stands") or f.get("lies") or sum(any(cv2.pointPolygonTest(h, tuple(map(float, c)), False) >= 0 for h in up) for c in [*inner, inner.mean(0)]) < 4):
                self.add(f)

    def pose(self, f, others, eye):
        """What its outline f says about how a thing rests: that it stands, and where, or that it lies, if that is clear. What isn't told apart lies: hardly anything stands by itself."""
        ways = rests(f, others, eye)
        flat, end = ways["flat"][0], ways["end"][0]
        out = dict(end=ways["end"][1:], seen={k: f[k] for k in ("x", "y", "turn", "long", "wide", "high")})
        expected = any(t.get("stands") and np.hypot(t["x"] - out["end"][0], t["y"] - out["end"][1]) < NEAR for t in self.things.values())
        if not f["whole"]:  # it can be told all the same whether what shall stand there does, if most of it is in the picture
            high, wide, long = sorted(f.get("size") or (0, 0, 0))
            way, box = ("end", (wide, high, long)) if end > flat else ("flat", (long, wide, high))
            if not (expected and long and max(end, flat) > .8 and abs(end - flat) > CLEAR and shows(eye, ways[way][1:], *box) > .75):
                return out
        out["whole"] = True
        if not f.get("size"):
            return out | erect(f, eye)
        if max(end, flat) < .6:  # like neither, so something hides a part of it
            return out | dict(whole=False)
        if abs(end - flat) < CLEAR / (5 if expected else 1):
            return out
        if end > flat:
            return out | upright(f | out)
        seen, known = np.zeros((2, eye.size[1] // 4, eye.size[0] // 4), np.uint8)
        cv2.fillPoly(seen, [np.int32(f["outline"]) // 4], 1)
        for t in self.things.values():
            if t.get("stands"):
                shape = np.zeros_like(seen)
                cv2.fillPoly(shape, [np.int32(covers(eye, [(t["x"], t["y"], t["turn"])], t["wide"], t["high"], t["long"])[0]) // 4], 1)
                known |= shape * ((shape & seen).sum() > .3 * shape.sum())
        return out | dict(lies=(seen & known).sum() < (flat - .15) * (seen | known).sum())  # else some that stand in a row look like one that lies

    def told(self, n, stands):
        """Somebody who sees it says whether number n stands."""
        t = self.things[n]
        seen = t.get("seen") or {k: t[k] for k in ("x", "y", "turn", "long", "wide", "high")}
        self.things[n] = (t | upright(t) if stands else {k: v for k, v in (t | seen).items() if k != "stands"}) | dict(told=seen)

    def text(self):
        """One line for each, for somebody who has to choose among them."""
        lines = []
        for n, t in sorted(self.things.items()):
            touching = [m for m, o in [*self.things.items()] if m != n and o.get("foot") == t.get("foot") and not {"open", "stands"} & {k for k in ("open", "stands") if o.get(k) or t.get(k)}
                        and cv2.rotatedRectangleIntersection(box(t, 5), box(o, 5))[0]]
            how = "in the jaws" if t.get("inhand") else f"has fallen over, its open end towards {t['turn']:.0f}, {t['wide']:.0f} wide there, {t['long']:.0f} long" if t.get("tipped") else f"stands upside down, on its open end, {t['wide']:.0f} wide there, {t['long']:.0f} high" if t.get("hollow") else f"open, {t['wide']:.0f} wide, {t['high']:.0f} high" + f", in it at least {t['holds']}" * bool(t.get("holds")) + f" (or behind it, as the camera sees it): {', '.join(t.get('shows', []))}" * bool(t.get("shows")) if t.get("open") else "stands on its " + ("top end, upside down" if t.get("top") == "down" else "end") if t.get("stands") else \
                f"lies, {t['long']:.0f} x {t['wide']:.0f}, " + (f"its top end towards {(t['turn'] + 180) % 360 - 180:.0f}" if t.get("parts") else f"turn {(t['turn'] + 90) % 180 - 90:.0f}") + ", touches " * bool(touching) + " and ".join(map(str, touching)) + ", only partly seen" * (not t["whole"])
            how += f", on top of number {t.get('on')}" * (t.get("on") is not None)
            how += ", but the last look couldn't tell whether it still stands there" * bool(t.get("doubt"))
            how += ", as you said: the cameras can't make it out" * bool(t.get("by_word"))
            how += ", further out than the hand gets" * bool(np.hypot(t["x"], t["y"]) > 430)
            how += ", further round than the base turns" * (not self.sides[0] < np.degrees(np.arctan2(t["y"], t["x"])) < self.sides[1])
            lines.append(f"{n}: {t['name'] or 'something unknown'}{'?' * (t.get('sure', 1) < .8)} at ({t['x']:.0f}, {t['y']:.0f}), {np.hypot(t['x'], t['y']):.0f} out, {how}")
        return "\n".join(lines) or "nothing that it knows of"

    def draw(self, im, eye):
        """The list on top of a picture from there, and a cross every 100 mm."""
        im, size = im.copy(), im.shape[1] / 1280
        dots = lambda places: np.int32(np.clip(np.nan_to_num(eye.pixel(places) * im.shape[1] / eye.size[0], nan=-1e4), -1e4, 1e4))
        ahead = lambda x, y: (np.r_[x, y, 0] - eye.at) @ eye.R[:, 2] > 30
        for x in range(100, 401, 100):
            for y in range(-200, 201, 100):
                if ahead(x, y):
                    p = dots([(x, y, 0)])[0]
                    cv2.drawMarker(im, tuple(map(int, p)), (255, 255, 255), cv2.MARKER_CROSS, round(14 * size) + 4, 1)
                    cv2.putText(im, f"{x},{y}", tuple(map(int, p + 5)), 0, .45 * size + .15, (255, 255, 255), 1, cv2.LINE_AA)
        for n, t in [*self.things.items()]:  # another thread may be at it
            if not ahead(t["x"], t["y"]) or t.get("inhand"):
                continue
            p = dots(edge(t))
            cv2.polylines(im, [p], True, GREEN if t.get("stands") or t.get("open") else YELLOW, 2)
            at = tuple(map(int, p.mean(0) + (-8 * size, 8 * size)))
            for color, thick in (((0, 0, 0), 5), (YELLOW, 2)):
                cv2.putText(im, str(n), at, 0, 1.1 * size + .2, color, thick, cv2.LINE_AA)
        return im
