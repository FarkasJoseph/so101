"""What the arm remembers. There are three kinds of that, each in files that a person can read:

    things.json   what it knows about a THING, by its name: how it looks, its sides, what one has to mind with it, which grips held
    moves/        how something is DONE, by what it is asked for: functions that have worked (.py), and moves that a person has shown it (.json)
    desk.jsonl    what lay WHERE AND WHEN, and who changed that: a line for each time a thing has moved, the newest last

server.py fills the first two, with about(), practice(), keep() and watch(). (notes.json is a scratchpad for programs. What was said stays in the open sessions of
Haiku and Opus, and is gone with them.) This file sees to the third. A line of it:

    {"when": "2026-12-25 14:03:20", "what": "eraser", "by": "put the eraser on the note", "order": "2026-12-25 14:03:05", "from": {"x": 161, "y": 17, "turn": 47, ...}, "to": {...}}

So back() can undo an order, put one thing back, or have the whole desk as it was ten minutes ago, and moved() can say who did what. Only plain code writes here, each
time that the desk is quiet again, and never a language model. The finder calls a thing by another one's name now and then. If that got in here, the arm would later
move the wrong thing. So this follows only what the arm has had between its jaws, and goes by these rules:

    What still looks the same inside its old outline hasn't moved. The finder isn't even asked for it.
    One outline is one thing, whatever people call it.
    Not seen isn't gone: only a place that is seen empty is.
    What is covered stays where it was.
    What the jaws hold goes where they put it.
"""
import json
import time
from itertools import groupby

import cv2
import numpy as np

from eyes import CHANGED, colour
from hands import Refused, turned
from names import WAYS
from sight import BASE, SHAPE, grow

OFF = 5  # mm that an outline may be off, though the thing hasn't moved
ALIKE = .4  # of 1: how much a thing somewhere else has to look like the one that is missing
ELSEWHERE = 30, 25  # mm and deg: nearer than that it still lies where it was, for somebody who wants it back where it lay before
WHEN = "%Y-%m-%d %H:%M:%S"


class Known(str):
    """A thing that the memory follows, by the name that the finder knows it by. It is that very one, also when others go by the same name: the one at `spot`."""
    spot = None  # its outline on the map. None: it is between the jaws, or nobody knows where it is
    place = None  # the same in numbers, as Thing.outline() has them, and what it lies `on`
    looks = None  # as Sight.looks() has them
    taken = None  # since the last look: where the arm took it, its outline there, and for which order
    lost = False  # its place looked different at the last look, but not empty, and the finder didn't see it anywhere


def box(place):
    """The outline that those numbers stand for, more or less."""
    x, y = float(place["x"] + BASE[0]), float(place["y"] + BASE[1])
    return cv2.fillPoly(np.zeros(SHAPE, np.uint8), [np.int32(cv2.boxPoints(((y, x), (place["long"], place["wide"]), 90 - place["turn"])).round())], 1) > 0


def within(a, b):
    """How much of the outline a lies in b."""
    return 0 if b is None else (a & grow(b, OFF)).sum() / a.sum()


def same(a, b):
    """Is that the outline of one and the same thing?"""
    return b is not None and min(within(a, b), within(b, a)) > .5


def apart(a, b):
    """How far those two places are from each other: mm, and deg."""
    return np.hypot(a["x"] - b["x"], a["y"] - b["y"]), abs((a["turn"] - b["turn"] + a["same"] / 2) % a["same"] - a["same"] / 2)


class Memory:
    def __init__(self, file, clock=time):
        self.file, self.clock = file, clock
        self.lines = [json.loads(line) for line in file.read_text("utf-8").splitlines()] if file.exists() else []
        self.known = {}  # {what a line calls it: Known}. A second pen is "pen #2"
        for line in self.lines:
            if "what" in line:
                k = self.known.setdefault(line["what"], Known(line["what"].split(" #")[0]))
                k.place, k.spot = line["to"] or line["from"], line["to"] and box(line["to"])
        self.holds = None  # what is between the jaws
        self.im, self.colours = None, None  # the last picture, and its colours from above
        self.said, self.order = "", (self.now(), "")  # the words of the last order, if quick.py has told, and when that was given and what it came to
        self.undoes = None  # the order that it is undoing. If that fails, another back() for the same words tries it again

    def now(self, ago=0):
        """ago: minutes."""
        return time.strftime(WHEN, time.localtime(self.clock.time() - 60 * ago))

    def write(self, **line):
        self.lines.append(dict(when=self.now(), **line))
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.lines[-1]) + "\n")

    # --- what happens ---

    def asked(self, words):
        """Somebody wants something. All programs from now on are for that."""
        self.said, self.order, self.undoes = words, (self.now(), words), None

    def begins(self, program):
        """A program. If nobody has said what for, it is an order of its own."""
        if not self.said:
            self.order = self.now(), program

    def takes(self, names, held):
        """The jaws have closed on what names.py had planned to take. held: did they get it?"""
        name, thing = names.took.name, names.took.thing
        there = [what for what, k in self.known.items() if same(thing.seen, k.spot)] + [what for what, k in self.known.items() if k == name and (k.spot is None or k.lost)]
        if there or held:
            what = there[0] if there else name + f" #{sum(k == name for k in self.known.values()) + 1}" * (name in self.known)
            k = self.known.setdefault(what, Known(name))
            k.taken = k.taken or (thing.outline() | dict(on=(k.place or {}).get("on")), thing.seen, self.order)
            if held:
                k.spot, k.looks, self.holds = None, names.looks(thing.seen), what

    def puts(self, outline, turn):
        """It has let go of what it held, there, turned by that much."""
        if self.holds:
            k, (x, y) = self.known[self.holds], np.argwhere(outline).mean(0) - BASE
            on = [what for what, o in self.known.items() if what != self.holds and within(outline, o.spot) > .5]
            k.taken = k.taken or (k.place, None, self.order)
            k.spot, k.place = outline, k.taken[0] | dict(x=round(float(x)), y=round(float(y)), turn=round(float(k.taken[0]["turn"] + turn)), on=on[0] if on else None)
            self.holds = None

    def sees(self, names):
        """Takes in how the desk is, now that nobody is at it, and writes down what has moved since the last time."""
        if names.im is self.im:
            return
        was, self.im, self.colours = self.colours, names.im, colour(cv2.remap(names.im, names.map, None, cv2.INTER_LINEAR))
        other = np.ones(SHAPE, bool) if was is None else np.linalg.norm(self.colours - was, axis=2) > CHANGED
        if not names.hands.held:
            self.holds = None  # a program has let go of it in its own way
        if self.holds and self.known[self.holds].taken:  # it is off the desk now
            self.note(self.known[self.holds], self.holds, None)
            self.known[self.holds].taken = None
        ask = {what: k for what, k in self.known.items() if what != self.holds and (k.spot is None or k.taken or other[k.spot].mean() > .1)}
        still = [k.spot for what, k in self.known.items() if what not in ask and k.spot is not None]
        fits = [(names.like(k, t.seen) + within(t.seen, k.spot), what, t) for what, k in ask.items() for t in names.things(k)]
        for fit, what, t in sorted(fits, key=lambda f: -f[0]):
            if fit > ALIKE and what in ask and not any(same(t.seen, spot) for spot in still):
                k = ask.pop(what)
                k.lost = False
                still.append(t.seen)
                now = t.outline() | dict(on=k.taken and (k.place or {}).get("on"))
                if max(apart(now, k.taken[0])) > OFF if k.taken else within(t.seen, k.spot) < .95:
                    self.note(k, what, now)
                    k.spot, k.looks = t.seen, names.looks(t.seen)
                k.spot, k.taken = t.seen if k.taken else k.spot, None  # otherwise as it was: a part of it may be covered
        for what, k in ask.items():  # the finder doesn't see these
            spot = k.taken[1] if k.spot is None and k.taken else k.spot
            if spot is not None and names.bare[spot].mean() > .8:
                self.note(k, what, None)
                k.spot = k.taken = None
            elif k.taken and k.spot is not None:  # but the arm has put this one there
                self.note(k, what, k.place)
                k.taken = None
            else:
                k.lost = True

    def note(self, k, what, to):
        place, _, (when, words) = k.taken or (k.place, None, (None, "somebody"))
        self.write(what=what, by=words, order=when, **{"from": place, "to": to})
        k.place = to or place

    # --- what one may ask of it ---

    def which(self, names, name):
        """What the diary calls that: the one that lies where the finder sees it. All of them, if several go by that name."""
        name = names.one(name)
        if not (mine := [what for what, k in self.known.items() if k == name]):
            seen = names.find(name).seen
            mine = [what for what, k in self.known.items() if same(seen, k.spot)]
        if not mine:
            raise Refused(f"it has never had hold of the {name}, so it doesn't know where that was")
        return mine

    def last(self):
        """The last order that has moved something and isn't undone. Undoing isn't undone itself: whoever says it twice goes back two orders."""
        over = {m[k] for m in self.lines if "undoes" in m for k in ("order", "undoes")}
        return max((m["order"] for m in self.lines if "what" in m and m["order"] and m["order"] not in over), default=None)

    def first(self):
        """The one that began it: the first order after the last hour without any."""
        orders, seconds = sorted({m["order"] for m in self.lines if "what" in m and m["order"]}), lambda when: time.mktime(time.strptime(when, WHEN))
        return next((b for a, b in zip(orders[-2::-1], orders[::-1]) if seconds(b) - seconds(a) > 3600), orders[0] if orders else None)

    def before(self, order=None, what=None, minutes=None):
        """[(what, where it lay)] before that order, before each of `what` was moved last, before anybody began, or so many minutes ago. What was moved last comes first."""
        moves, then = [m for m in self.lines if "what" in m], {}
        if minutes:
            moves = [m for m in moves if m["when"] > self.now(minutes)]
        elif what == "everything":
            moves = moves[next((i for i, m in enumerate(moves) if m["order"] and m["order"] == self.first()), len(moves)):]
        elif what:
            last = {m["what"]: m for m in moves if m["what"] in what and any(d > e for d, e in zip(apart(m["from"], self.known[m["what"]].place), ELSEWHERE))}
            moves = [m for m in moves if m["what"] in last and (m is last[m["what"]] or m["order"] and m["order"] == last[m["what"]]["order"])]
        else:
            moves = [m for m in moves if order and m["order"] == order]
        for m in moves:
            then.setdefault(m["what"], m["from"])
        if not then:
            raise Refused("nothing that it knows of has been moved since then")
        return [*then.items()][::-1]

    def back(self, robot, what=None, minutes=None):
        """Puts things back where they lay: all that the last order has moved, or `what`, or everything as it was so many minutes ago."""
        names, undo, facts = robot.fresh(), not what and not minutes, []
        if undo and not self.undoes and self.last():
            self.undoes = self.last()
            self.write(order=self.order[0], undoes=self.undoes)
        for w, p in self.before(self.undoes, what if what in (None, "everything") else self.which(names, what), minutes):  # how something round is turned doesn't matter
            facts.append((self.known[w], "on", self.known[p["on"]]) if p["on"] else (self.known[w], "at", names.pixel((p["x"], p["y"])), p["turn"] if p["same"] > 1 else None))
        robot.job(*facts)
        if undo:
            robot.say("undone:", next(m["by"] for m in self.lines if m.get("order") == self.undoes and "by" in m))
            self.undoes = None

    def tells(self, names, what=None):
        """In words: who has moved that last, when, and where it lay before. Without a name: all that has been moved in the last hour."""
        mine = what and self.which(names, what)
        moves = [m for m in self.lines if m.get("what") in mine][-1:] if what else [m for m in self.lines if "what" in m and m["when"] > self.now(60)]
        said = []
        for order, lines in groupby(moves, key=lambda m: m["order"] or m["when"]):
            m, *more = lines
            things = " and ".join(dict.fromkeys(f"the {o['what']}" for o in (m, *more)))
            said.append(f"At {m['when'][11:16]} " + (f"the arm moved {things} ({m['by'].splitlines()[0][:60]})" if m["order"] else f"somebody moved {things}"))
        return ". ".join(said[-6:] or ["Nothing that it knows of has been moved"]) + (f". Before that it lay {self.where(m['from'], m['what'])}" if what and moves else "")

    def where(self, place, what):
        """Where that is, for a person: as seen from what is nearest to it now, with the arm's own left and right."""
        if place["on"]:
            return f"on the {self.known[place['on']]}"
        near = [(np.hypot(u, v), np.degrees(np.arctan2(v, u)), k) for w, k in self.known.items() if w != what and k.spot is not None
                for u, v in [(place["x"] - k.place["x"], place["y"] - k.place["y"])]]
        far, way, other = min(near, default=(np.hypot(place["x"], place["y"]), np.degrees(np.arctan2(place["y"], place["x"])), "arm"))
        return f"where the {other} is now" if far < 30 else f"{far / 10:.0f} cm {min(WAYS, key=lambda w: abs(turned(way - WAYS[w])))} the {other}"
