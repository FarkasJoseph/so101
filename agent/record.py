"""What lies on the desk, as far as the arm knows: one numbered list, for all that think and all that act. Each look puts it right, and each move says what it has
changed. draw() puts it on top of a picture, so that whoever sees that also sees where the arm is wrong.

Places are mm in the arm's work frame: x ahead of its base, y to its left. turn: the direction of a thing's long side, deg from x towards y.
"""
import collections

import cv2
import numpy as np

NEAR = 40  # mm: what a look finds no further from where one lay is that one
YELLOW, GREEN = (0, 235, 255), (90, 255, 90)


def apart(a, b):
    return float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))


def box(t, more=0):
    """The rectangle that it covers on the desk, as cv2 has them. What stands covers only its foot."""
    long, wide = (t["wide"], t["high"]) if t.get("stands") else (t["long"], t["wide"])
    return (float(t["x"]), float(t["y"])), (float(long + more), float(wide + more)), float(t["turn"])


def edge(t):
    """Its outline as one sees it from above, (x, y, z) mm: around its top."""
    if t.get("open"):
        a = np.linspace(0, 2 * np.pi, 30)
        return np.c_[t["x"] + t["wide"] / 2 * np.cos(a), t["y"] + t["wide"] / 2 * np.sin(a), np.full(30, t["high"])]
    return np.c_[cv2.boxPoints(box(t)), np.full(4, t["long"] if t.get("stands") else t["high"])]


def across(t, x, y):
    """Does that thing lie over this place?"""
    a, (dx, dy) = np.radians(t["turn"]), (x - t["x"], y - t["y"])
    return abs(dx * np.cos(a) + dy * np.sin(a)) < t["long"] / 2 + 5 and abs(dy * np.cos(a) - dx * np.sin(a)) < t["wide"] / 2 + 2


def foot(f, thing, camera):
    """Where what stands there really stands, by its outline f as if it were flat: that reaches from its foot to beyond it, away from the camera."""
    corners = cv2.boxPoints(box(f))
    a, b = sorted(corners, key=lambda c: np.hypot(*(c - camera[:2])))[:2]
    middle, way = (a + b) / 2, np.array([thing["x"], thing["y"]]) - camera[:2]
    x, y = middle + thing["high"] / 2 * way / max(np.hypot(*way), 1)
    return dict(x=float(x), y=float(y), turn=float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))))


def hides(t, camera):
    """The part of the desk that a camera at that place can't see for what stands there: its foot, and what lies behind it. 12 mm more all around, for the list is that far off now and then."""
    foot = cv2.boxPoints(box(dict(x=t["x"], y=t["y"], turn=t["turn"], long=t["wide"], wide=t["high"]), 24))
    return cv2.convexHull(np.float32([*foot, *foot + (foot - camera[:2]) * t["long"] / max(camera[2] - t["long"], 1)]))


class Desk:
    def __init__(self):
        self.things, self.held, self.n = {}, [], 0  # held: what it has in its jaws, as it lay before
        self.near = None  # where the wrist's camera has looked last, and when: (x, y, s)
        self.further = None  # how much further out than it was thought to be the camera at the side has just seen something stand (mm)
        self.went = collections.deque(maxlen=8)  # the last of those, of what the hand has set down there
        self.tries = []  # what the moves have measured about themselves since the last answer. It goes in the log, for them to learn from

    def astray(self):
        """How much further out than the hand thinks things come to stand (mm). Below 0: nearer. The arm hangs a little in its joints, and its servos don't feel that."""
        return float(np.median(self.went or [0]))

    def add(self, thing):
        self.n += 1
        self.things[self.n] = thing
        return self.n

    def inside(self, thing, eye):
        """The number of the open thing that it is in. In there it lies up to 5 cm over the desk, so it seems to be further from the camera than it is."""
        for n, cup in self.things.items():
            if cup.get("open") and thing is not cup:
                c, r = np.array([cup["x"], cup["y"]]), cup["wide"] / 2
                away, at = eye.place(eye.pixel([*c, 50])) - c, np.array([thing["x"], thing["y"]]) - c
                far = max(np.hypot(*away), 1)
                if -.7 * r < at @ away / far < far + .8 * r and abs(at[0] * away[1] - at[1] * away[0]) / far < .8 * r:
                    return n

    def saw(self, found, bare, eye, sure=None):
        """found: what a look shows, as names.all_round() says it. bare(places): whether the desk is bare there, None if that can't be seen. eye: what looked. sure: the number of what
        stands there, whatever this look says, because others have just shown it from better places."""
        cups, was = [f for f in found if f.get("open")], {}  # first, for what lies in them
        for _, n, i in sorted((apart(t, cup), n, i) for n, t in self.things.items() for i, cup in enumerate(cups) if t["name"] == cup["name"]):
            if n not in was.values() and i not in was:
                was[i] = n
        for n, t in [*self.things.items()]:
            if t.get("open") and n not in was.values() and any(t["name"] == cup["name"] for cup in cups) and bare([(t["x"], t["y"])])[0]:
                del self.things[n]
        for i, cup in enumerate(cups):
            n = was.get(i) or self.add({})
            self.things[n] = {**self.things[n], **cup, "holds": 0}
        inside = {}
        for f in found:
            if not f.get("open") and (n := self.inside(f, eye)):
                inside[n], f["in"] = inside.get(n, 0) + 1, n
        for n, seen in inside.items():
            self.things[n]["holds"] = max(self.things[n].get("holds", 0), seen)  # from some places it sees fewer of them
        found = [f for f in found if not f.get("open") and not f.get("in")]
        up = {n: t for n, t in self.things.items() if t.get("stands")}

        def flat(t, f):
            """Is that outline as large as this thing is when it lies? What stands can also look as long as that, from the side."""
            if np.allclose(t.get("told", 1e9), (f["x"], f["y"], f["long"]), atol=10):  # that one stands, as somebody has said
                return False
            looks = t["high"] + t["long"] * apart(t, dict(x=eye.at[0], y=eye.at[1])) / max(eye.at[2] - t["long"], 1)
            return f["whole"] and .8 < f["long"] / t["long"] < 1.15 and .75 < f["wide"] / t["wide"] < 1.2 and abs(f["long"] - looks) > 8
        feet = sorted((apart(where := foot(f, t, eye.at), t), n, i, where) for n, t in up.items() for i, f in enumerate(found) if f["whole"] and not flat(t, f))
        taken = {}  # which outline is which of those that stand
        for far, n, i, where in feet:
            if far < 25 and n not in taken and i not in taken.values():
                taken[n] = i
                if abs((where["turn"] - up[n]["turn"] + 90) % 180 - 90) < 30 and not (up[n].get("placed") and far < 20):  # else that was another edge of it. In a row this look is over 1 cm off
                    self.things[n] = up[n] | where
        lost = {n: t for n, t in up.items() if n not in taken}
        away = [np.array([t["x"], t["y"]]) - eye.at[:2] for t in lost.values()]
        behind = [(t["x"] + 5 * dx / max(np.hypot(dx, dy), 40), t["y"] + 5 * dy / max(np.hypot(dx, dy), 40)) for t, (dx, dy) in zip(lost.values(), away)]  # what stands hides the desk behind it
        for (n, t), at, is_bare in zip(lost.items(), behind, bare(behind) if lost else []):
            if n == sure or t.get("placed") and any(f["name"] == t["name"] and apart(t, f) < 35 and not flat(t, f) for f in found):
                continue
            if is_bare or is_bare is False and any(flat(t, f) and across(f, *at) for f in found):
                del self.things[n], up[n]
        found = [f for i, f in enumerate(found) if i not in taken.values()]
        lay = {n: t for n, t in self.things.items() if not t.get("open") and not t.get("stands")}
        near = sorted((apart(t, f) + 30 * (t["name"] != f["name"]), n, i) for n, t in lay.items() for i, f in enumerate(found))
        same = {}

        def went(t, f):
            """The only one of its kind that it knew, and it isn't where it lay any more: so it has been moved."""
            return f["name"] == t["name"] and sum(o["name"] == t["name"] for o in lay.values()) == 1 and bare([(t["x"], t["y"])])[0]
        for far, n, i in near:
            if n not in same and i not in same.values() and (far < NEAR or went(lay[n], found[i])):
                same[n] = i
        for n, i in same.items():
            if found[i]["whole"] or not lay[n]["whole"]:
                self.things[n] = found[i]
        up = [hides(t, eye.at) for t in self.things.values() if t.get("stands")]
        for i, f in enumerate(found):
            inner = cv2.boxPoints(((f["x"], f["y"]), (f["long"] * .7, f["wide"] * .7), f["turn"]))  # what stands looks as if it lay on the desk there, too
            if i not in same.values() and sum(any(cv2.pointPolygonTest(h, tuple(map(float, c)), False) >= 0 for h in up) for c in [*inner, inner.mean(0)]) < 4:
                size = sorted(f.get("size") or ())  # of such a thing, if that is known: seen whole and much shorter than it is long, it can only stand
                self.add(f if not size or not f["whole"] or f["long"] > .8 * size[2] or f["wide"] > 1.3 * size[1] else self.upright(f, eye))
        gone = [n for n in lay if n not in same]
        for n, is_bare in zip(gone, bare([(lay[n]["x"], lay[n]["y"]) for n in gone]) if gone else []):
            if is_bare:
                del self.things[n]

    def upright(self, f, eye):
        """What stands there, by its outline f as if it were flat."""
        high, wide, long = sorted(f.get("size") or (f["high"], f["wide"], f["long"]))
        t = f | dict(long=long, wide=wide, high=high)
        return t | foot(f, t, eye.at) | dict(stands=True)

    def told(self, n, stands, eye):
        """Somebody who sees it says whether number n stands."""
        t = self.things[n]
        self.things[n] = self.upright(t, eye) | dict(told=(t["x"], t["y"], t["long"])) if stands else {k: v for k, v in t.items() if k not in ("stands", "told")} | dict(whole=False)

    def text(self):
        """One line for each, for somebody who has to choose among them."""
        lines = []
        for n, t in sorted(self.things.items()):
            touching = [m for m, o in [*self.things.items()] if m != n and not {"open", "stands"} & {k for k in ("open", "stands") if o.get(k) or t.get(k)}
                        and cv2.rotatedRectangleIntersection(box(t, 5), box(o, 5))[0]]
            how = f"open, {t['wide']:.0f} wide, {t['high']:.0f} high" + f", in it at least {t['holds']}" * bool(t.get("holds")) if t.get("open") else "stands on its end" if t.get("stands") else \
                f"lies, {t['long']:.0f} x {t['wide']:.0f}, turn {t['turn']:.0f}" + ", touches " * bool(touching) + " and ".join(map(str, touching)) + ", only partly seen" * (not t["whole"])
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
            if not ahead(t["x"], t["y"]):
                continue
            p = dots(edge(t))
            cv2.polylines(im, [p], True, GREEN if t.get("stands") or t.get("open") else YELLOW, 2)
            at = tuple(map(int, p.mean(0) + (-8 * size, 8 * size)))
            for color, thick in (((0, 0, 0), 5), (YELLOW, 2)):
                cv2.putText(im, str(n), at, 0, 1.1 * size + .2, color, thick, cv2.LINE_AA)
        return im
