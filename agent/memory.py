"""What the arm remembers. There are three kinds of that, each in files that a person can read:

    things.json   what it knows about a THING, by its name: how it looks, its sides, what one has to mind with it, which grips held
    moves/        how something is DONE, by what it is asked for: functions that have worked (.py), and moves that a person has shown it (.json)
    desk.jsonl    what lay WHERE AND WHEN, and who changed that: a line for each time a thing has moved, the newest last

server.py fills the first two, with about(), practice(), keep() and watch(). (notes.json is a scratchpad for programs. What was said stays in the open sessions of
Haiku and Opus, and is gone with them.) This file sees to the third, a diary, and to what follows from it: where each thing is now. A line of it:

    {"when": "2026-12-25 14:03:20", "what": "eraser", "by": "put the eraser on the note", "order": "2026-12-25 14:03:05", "from": {"x": 161, "y": 17, "turn": 47, ...}, "to": {...}}

"order" is when it was given. {"undoing": an order} says that this one has only put things back, and {"undone": an order} that all of that one is put back.

So back() can undo an order, put one thing back, or have the whole desk as it was ten minutes ago, and moved() can say who did what. Only plain code writes here, each
time that the desk is quiet again, and never a language model. The finder calls a thing by another one's name now and then. If that got in here, the arm would later
move the wrong thing. So this follows only what the arm has had between its jaws, and goes by these rules:

    What still looks the same inside its old outline hasn't moved. The finder isn't even asked for it.
    One outline is one thing, whatever people call it.
    Not seen isn't gone: only a place that is seen empty is.
    What is covered stays where it was.
    What the jaws hold goes where they put it.
    What else has moved in the meantime the arm has pushed, unless it saw somebody.
"""
import contextlib
import json
import time
from itertools import groupby

import cv2
import numpy as np

from eyes import unlike
from hands import Refused, turned
from names import WAYS
from sight import BASE, SHAPE, Thing, grow

OFF = 5  # mm (or deg) that an outline may be off, though the thing hasn't moved
ALIKE = .4  # of 1: how much a thing somewhere else has to look like the one that is missing, if it has been there before
ELSEWHERE = 30, 25  # mm and deg: nearer than that it still lies where it was, for somebody who wants it back where it lay before
WHEN = "%Y-%m-%d %H:%M:%S"


class Known(str):
    """A thing that the memory follows, by the name that the finder knows it by. It is that very one, also when others go by the same name: the one at `spot`."""
    place = None  # where the diary has it: the numbers of Thing.outline()
    spot = None  # its outline on the map, where it should be now. None: it is between the jaws, or nobody knows where
    looks = None  # as Sight.looks() has them
    order = None  # the one that the arm has taken it for, (when, words), until that is in the diary
    lost = False  # its place looked different at the last look, but not empty, and the finder didn't see it anywhere


def box(place):
    """The outline that those numbers stand for, more or less."""
    x, y = float(place["x"] + BASE[0]), float(place["y"] + BASE[1])
    return cv2.fillPoly(np.zeros(SHAPE, np.uint8), [np.int32(cv2.boxPoints(((y, x), (place["long"], place["wide"]), 90 - place["turn"])).round())], 1) > 0


def within(a, b):
    """How much of the outline a lies in b."""
    return 0 if b is None else (a & grow(b, OFF)).sum() / a.sum()


def match(a, b):
    """Is that the outline of one and the same thing?"""
    return within(a, b) > .5 and within(b, a) > .5


def apart(a, b):
    """How far those two places are from each other: mm, and deg."""
    return np.hypot(a["x"] - b["x"], a["y"] - b["y"]), abs((a["turn"] - b["turn"] + a["same"] / 2) % a["same"] - a["same"] / 2)


class Memory:
    def __init__(self, file, clock=time):
        self.file, self.clock = file, clock
        self.lines = []
        for line in file.read_text("utf-8", "replace").splitlines() if file.exists() else ():
            with contextlib.suppress(ValueError):  # the PC froze while it was written
                self.lines.append(json.loads(line))
        self.known = {}  # {what the diary calls it: Known}, what has moved last at the end: that lies on top. A second pen is "pen #2"
        for line in self.lines:
            if "what" in line:
                k = self.known[line["what"]] = self.known.pop(line["what"], Known(line["what"].split(" #")[0]))
                k.place, k.spot = line["to"] or line["from"], line["to"] and box(line["to"])
        self.holds = None  # what is between the jaws
        self.did = None  # the order, if the arm has taken or put something for it since the last look
        self.hand = False  # has it seen somebody since then?
        self.acted = None  # the last order that the arm has moved for, whether or not a thing moved
        self.im, self.top = None, None  # the last picture, and the desk from above in it
        self.said, self.order = "", (self.now(), "")  # the person's words, if quick.py has told them, and the order that the arm is at: (when, words)

    def now(self, ago=0):
        """ago: minutes."""
        return time.strftime(WHEN, time.localtime(self.clock.time() - 60 * ago))

    def write(self, **line):
        self.lines.append(dict(when=self.now(), **line))
        with open(self.file, "a", encoding="utf-8") as f:
            f.write("\n" + json.dumps(self.lines[-1]))  # not in a line that was cut off

    # --- what happens ---

    def asked(self, words):
        """Somebody wants something. All programs from now on are for that."""
        self.said, self.order = words, (self.now(), words)

    def begins(self, program):
        """A program. If nobody has said what for, it is an order of its own."""
        if not self.said:
            self.order = self.now(), program

    def takes(self, names, held):
        """The jaws have closed on what names.py had planned to take. held: did they get it?"""
        name, thing = names.took.name, names.took.thing
        there = [what for what, k in reversed(self.known.items()) if match(thing.seen, k.spot)] + [what for what, k in self.known.items() if k == name and (k.spot is None or k.lost or (names.bare | thing.seen)[k.spot].mean() > .8)]
        if there or held:
            what = there[0] if there else name + f" #{sum(k == name for k in self.known.values()) + 1}" * (name in self.known)
            k = self.known.setdefault(what, Known(name))
            if not k.order:
                if k.place and not match(thing.seen, k.spot):
                    self.note(what, thing)  # somebody has put it there, and sees() didn't know it again
                k.place, k.order = thing.outline(), self.order
            if held:
                k.spot, k.looks, self.holds = None, names.looks(thing.seen), what
        self.did = self.order

    def puts(self, outline):
        """It has let go of what it held, there."""
        if self.holds:
            k = self.known[self.holds]
            k.spot, k.order, self.holds, self.did = outline, k.order or self.order, None, self.order

    def sees(self, names):
        """Takes in how the desk is, now that nobody is at it, and writes down what has moved since the last time."""
        if names.im is self.im:
            return
        was, self.im, self.top = self.top, names.im, cv2.remap(names.im, names.map, None, cv2.INTER_LINEAR)
        other = np.ones(SHAPE, bool) if was is None else unlike(was, self.top)
        if not names.hands.held:
            self.holds = None  # a program has let go of it in its own way
        elif self.holds and self.known[self.holds].order:
            self.note(self.holds, None)  # it is off the desk
        ask = {what: k for what, k in self.known.items() if what != self.holds and (k.spot is None or k.lost or k.order or other[k.spot].mean() > .1)}
        still = [k.spot for what, k in self.known.items() if what not in ask and k.spot is not None]
        empty = {what for what, k in ask.items() if names.bare[box(k.place) if k.spot is None else k.spot].mean() > .8}
        # how much it looks like itself there, whether that is its old place, and whether something new lies there
        fits = [(names.like(k, t.seen) + within(t.seen, k.spot) + .3 * other[t.seen].mean(), what, t) for what, k in ask.items() for t in names.things(k)]
        fits += [(ALIKE, what, Thing(k.spot, 0, names.eye.at)) for what, k in ask.items() if k.order and k.spot is not None and what not in empty]  # where the arm has put it
        for fit, what, t in sorted(fits, key=lambda f: -f[0]):
            if fit >= ALIKE and what in ask and not any(match(t.seen, spot) for spot in still):
                k = ask.pop(what)
                still.append(t.seen)
                if max(apart(t.outline(), k.place)) > OFF if k.order or was is None else within(t.seen, k.spot) < .95:
                    self.note(what, t)
                elif k.order or was is None:  # it lies where the arm took it, or where it was before the server started
                    k.spot, k.order = t.seen, None
                k.lost = False
        for what, k in ask.items():
            if what in empty and (k.spot is not None or k.order):
                self.note(what, None)
            k.lost = True
        self.did, self.hand = None, False

    def note(self, what, thing):
        """Writes down that it lies elsewhere now, or not on the desk any more."""
        k = self.known[what] = self.known.pop(what)
        pushed = self.did if k.spot is not None and not k.lost and not self.hand else None  # not if it was away before that
        order, by = k.order or pushed or (None, "somebody")
        to = thing and thing.outline()
        self.write(what=what, by=by, order=order, **{"from": k.place, "to": to})
        k.place, k.spot, k.order = to or k.place, thing and thing.seen, None

    # --- what one may ask of it ---

    def which(self, names, name):
        """What the diary calls that. All of them, if several go by that name. If none does, the one that lies where the finder sees it."""
        name = names.one(name)
        mine = [what for what, k in self.known.items() if k == name]
        if not mine:
            seen = names.find(name).seen
            mine = [what for what, k in self.known.items() if match(seen, k.spot)]
        if not mine:
            raise Refused(f"it has never had hold of the {name}, so it doesn't know where that was")
        return mine

    def last(self):
        """The last order that has moved something, isn't undone, and was no undoing itself: whoever says "undo that" twice goes back two orders."""
        over = {m.get("undoing") or m.get("undone") for m in self.lines}
        return max((m["order"] for m in self.lines if "what" in m and m["order"] and m["order"] not in over), default=None)

    def first(self):
        """The order that began it: the first one after the last hour without any."""
        first, seconds = None, lambda when: time.mktime(time.strptime(when, WHEN))
        for order in sorted({m["order"] for m in self.lines if "what" in m and m["order"]}, reverse=True):
            if first and seconds(first) - seconds(order) > 3600:
                break
            first = order
        return first

    def moves(self, order=None, what=None, minutes=None):
        """The lines of that order, or those of the last time that each of `what` was taken elsewhere, or all since the first order, or since so many minutes ago."""
        moves = [m for m in self.lines if "what" in m]
        if minutes:
            return [m for m in moves if m["when"] > self.now(minutes)]
        if what == "everything":
            return [m for m in moves if self.first() and m["when"] >= self.first()]
        if what:  # an order can have moved it twice: aside, and then to its place
            last = {m["what"]: m for m in moves if m["what"] in what and any(d > e for d, e in zip(apart(m["from"], self.known[m["what"]].place), ELSEWHERE))}
            return [m for m in moves if m["what"] in last and (m is last[m["what"]] or m["order"] and m["order"] == last[m["what"]]["order"])]
        return [m for m in moves if order and m["order"] == order]

    def before(self, **which):
        """[(what, where it lay before those moves)]. What was moved last comes first."""
        then = {}
        for m in self.moves(**which):
            then.setdefault(m["what"], m["from"])
        if not then:
            raise Refused("nothing that it knows of has been moved since then")
        return [*then.items()][::-1]

    def back(self, robot, what=None, minutes=None):
        """Puts things back where they lay: all that the last order has moved, or `what`, or everything as it was so many minutes ago."""
        names, order, facts = robot.fresh(), None, []
        if not what and not minutes:
            order, acted, self.acted = self.last(), self.acted, None  # so that whoever says it once more gets to the order before that
            if acted and acted[0] > (order or "") and not any(acted[0] in (m.get("undoing"), m.get("undone")) for m in self.lines):
                return robot.say(f"for {acted[1]!r} the arm hasn't moved anything that it knows of, so there is nothing to put back")
            self.write(undoing=self.order[0])
        for w, p in self.before(order=order, what=what if what in (None, "everything") else self.which(names, what), minutes=minutes):
            facts.append((self.known[w], "at", names.pixel((p["x"], p["y"])), p["turn"] if p["same"] > 1 else None))  # how something round is turned doesn't matter
        robot.job(*facts)
        if order:  # all of it. If something was in the way, the next back() tries that order again
            self.write(undone=order)
            robot.say("undone:", next(m["by"] for m in self.lines if m.get("order") == order))
            self.order = self.now(), self.order[1]  # what else was asked for with that is no undoing

    def tells(self, names, what=None):
        """In words: who has moved that last, when, and where it lay before. Without a name: all that has been moved in the last hour."""
        moves, said = self.moves(what=self.which(names, what)[-1:]) if what else self.moves(minutes=60), []
        for _, lines in groupby(moves, key=lambda m: m["order"] or m["when"]):
            m, *more = lines
            things = " and ".join(dict.fromkeys(f"the {o['what']}" for o in (m, *more)))
            said.append(f"At {m['when'][11:16]} " + f"on {m['when'][:10]} " * (m["when"][:10] != self.now()[:10]) + (f"the arm moved {things} ({m['by'].splitlines()[0][:60]})" if m["order"] else f"somebody moved {things}"))
        return ". ".join(said[-6:] or ["Nothing that it knows of has been moved" + " in the last hour" * (not what)]) + (f". Before that it lay {self.where(moves[0]['from'], moves[0]['what'])}" if what and moves else "")

    def where(self, place, what):
        """Where that is, for a person: as seen from what is nearest to it now, with the arm's own left and right."""
        near = [(np.hypot(u, v), np.degrees(np.arctan2(v, u)), k) for w, k in self.known.items() if w != what and k.spot is not None
                for u, v in [(place["x"] - k.place["x"], place["y"] - k.place["y"])]]
        far, way, other = min(near, default=(np.hypot(place["x"], place["y"]), np.degrees(np.arctan2(place["y"], place["x"])), "arm"))
        return f"where the {other} is now" if far < 30 else f"{far / 10:.0f} cm {min(WAYS, key=lambda w: abs(turned(way - WAYS[w])))} the {other}"
