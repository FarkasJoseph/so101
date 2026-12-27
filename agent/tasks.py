"""Desks for the simulated arm, with something to ask and a check of whether it was done. The agent never sees the check."""
import numpy as np

from table import Thing

REACH, SIDE = (125, 240), 50  # mm from the base, and deg to either side
TAKEN = []  # where something stands that isn't one of the things


def cube(color):
    return Thing(f"{color} cube", color, (24, 24, 24))


def pad(color):
    return Thing(f"{color} pad", color, (56, 56, 1), shape="pad")


def battery():
    return Thing("battery", "orange", (50, 14, 14), shape="rod")


def scatter(rng, things, on):
    """Puts the things that have no place yet down at random, with room for the jaws between them. on: {a thing: what it starts on top of}."""
    named, room = {t.name: t for t in things}, lambda t: 125 if t.shape == "chest" else max(31, t.size[0] / 2 + 10)
    loose, stays, put = [t for t in things if t.name not in on and not t.x], TAKEN + [t for t in things if t.x], []
    while len(put) < len(loose + stays):
        put = [*stays]
        for t in loose:
            for _ in range(50):
                r, a = rng.uniform(*REACH), np.radians(rng.uniform(-SIDE, SIDE))
                t.x, t.y, t.turn = r * np.cos(a), r * np.sin(a), 0 if t.shape == "pad" else rng.uniform(0, 180)
                if t.shape == "chest":  # far enough out, and its drawer to the arm, to have it in reach when it is open
                    t.x, t.y, t.turn = 235 * np.cos(a), 235 * np.sin(a), np.degrees(a) + 180 + rng.uniform(-40, 40)
                if t.shape == "keyboard":  # the space bar towards the arm
                    t.x, t.y, t.turn = rng.uniform(190, 210), rng.uniform(-10, 10), rng.uniform(-98, -82)
                if all(np.hypot(t.x - o.x, t.y - o.y) > room(t) + room(o) for o in put):
                    put.append(t)
                    break
    for top, below in on.items():
        a, b = named[top], named[below]
        a.x, a.y, a.z, a.turn = b.x, b.y, b.z + b.size[2], b.turn
    return things


def on(table, a, b, near=25):
    """Is a standing on b?"""
    p, q, A, B = table.place(a), table.place(b), table.named[a], table.named[b]
    return np.linalg.norm(p[:2] - q[:2]) < near and abs(p[2] - q[2] - (A.size[2] + B.size[2]) / 2) < 4


def alone(table, a):
    """Is a on the desk itself, within reach?"""
    x, y, z = table.place(a)
    return abs(z - table.named[a].size[2] / 2) < 4 and 90 < np.hypot(x, y) < 330


def order(table, names):
    """Are they on the desk in a line, from left to right in the picture? The camera faces the arm."""
    p = np.array([table.place(n) for n in names])
    return all(np.diff(p[:, 1]) > 20) and np.ptp(p[:, 0]) < 25 and all(alone(table, n) for n in names)


COLORS = ["red", "green", "blue", "yellow"]
TASKS = {  # name: (what to ask, the things, what starts on what, the check)
    "one": ("Put the red cube on the blue pad.",
            lambda: [cube("red"), pad("blue"), cube("green"), pad("yellow")], {},
            lambda t: on(t, "red cube", "blue pad")),
    "sort": ("Put every cube on the pad of its own colour.",
             lambda: [f(c) for c in COLORS[:3] for f in (cube, pad)], {},
             lambda t: all(on(t, f"{c} cube", f"{c} pad") for c in COLORS[:3])),
    "stack": ("Stack the three cubes on the grey pad: blue at the bottom, then green, then red on top.",
              lambda: [*map(cube, COLORS[:3]), pad("grey")], {},
              lambda t: on(t, "blue cube", "grey pad") and on(t, "green cube", "blue cube", 12) and on(t, "red cube", "green cube", 12)),
    "unstack": ("There is a tower of two cubes. Put the top one on the yellow pad and leave the other where it is.",
                lambda: [cube("red"), cube("blue"), pad("yellow"), pad("purple")], {"red cube": "blue cube"},
                lambda t: on(t, "red cube", "yellow pad") and alone(t, "blue cube")),
    "clear": ("Clear the pads: nothing may be left on them, but everything has to stay on the desk where the arm can reach it.",
              lambda: [pad("blue"), pad("red"), pad("green"), cube("yellow"), cube("purple"), battery()],
              {"yellow cube": "blue pad", "purple cube": "red pad", "battery": "green pad"},
              lambda t: all(alone(t, a) for a in ("yellow cube", "purple cube", "battery")) and
              all(np.abs(t.place(a)[:2] - t.place(p)[:2]).max() > 36 for a in ("yellow cube", "purple cube", "battery") for p in ("blue pad", "red pad", "green pad"))),
    "swap": ("Swap the red cube and the blue cube: each has to end up where the other one is now.",
             lambda: [cube("red"), cube("blue"), pad("white")], {},
             lambda t: all(np.linalg.norm(t.place(f"{a} cube")[:2] - t.start[f"{b} cube"][:2]) < 15 and alone(t, f"{a} cube") for a, b in (("red", "blue"), ("blue", "red")))),
    "line": ("Line the four cubes up from left to right as you see them, middles about 4 cm apart: red, yellow, green, blue.",
             lambda: [*map(cube, COLORS)], {},
             lambda t: order(t, [f"{c} cube" for c in ("red", "yellow", "green", "blue")])),
    "sizes": ("Put the longest thing on the red pad and the widest thing on the blue pad.",
              lambda: [Thing("marker", "black", (120, 14, 14), shape="rod"), Thing("block", "white", (50, 38, 26)), cube("green"), battery(), pad("red"), pad("blue")], {},
              lambda t: on(t, "marker", "red pad") and on(t, "block", "blue pad")),
    "remote": ("The TV remote went dead. Put the thing I need on the green pad.",
               lambda: [battery(), Thing("eraser", "pink", (42, 18, 12)), Thing("bottle cap", "blue", (30, 30, 14), shape="disc"), cube("yellow"), pad("green"), pad("red")], {},
               lambda t: on(t, "battery", "green pad")),
    "drawer": ("Put the red cube in the drawer and close the drawer.",
               lambda: [Thing("chest", "white", (70, 66, 39), shape="chest"), cube("red"), cube("green")], {},
               lambda t: t.pulled("chest") < 8 and np.linalg.norm(t.place("red cube")[:2] - t.place("chest")[:2]) < 30 and t.place("red cube")[2] < 25),
    "email": ("Type an email to Sam that says I'm running ten minutes late.",
              lambda: [Thing("keyboard", "black", (330, 130, 22), shape="keyboard")], {},
              lambda t: all(word in t.text.lower() for word in ("sam", "minutes", "late"))),
    "note": ("Put the eraser on the note.",
             lambda: [Thing("eraser", "pink", (58, 20, 12)), Thing("note", "yellow", (76, 76, 1), shape="pad")], {},
             lambda t: on(t, "eraser", "note")),
    "empty": ("Calibrate the camera.", lambda: [], {}, lambda t: None),
    "tidy": ("Tidy the desk up a bit.",
             lambda: [Thing("marker", "blue", (120, 14, 14), shape="rod"), Thing("eraser", "white", (42, 18, 12)), battery(), cube("red"), cube("green"), pad("grey")], {},
             lambda t: None),
}


def desk(name, seed=0):
    """(what to ask, the things on the desk, the check) for a task."""
    ask, things, stacked, check = TASKS[name]
    return ask, scatter(np.random.default_rng([seed, *name.encode()]), things(), stacked), check
