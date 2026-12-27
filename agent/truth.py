"""What really happened at a simulated desk, by where everything was and what the fingers touched, and never by what the arm says."""
import collections
import types

import cv2
import mujoco
import numpy as np

from pretend import kind

EVERY = .04  # s from one record to the next
WAIT = 2.5  # s after which what the jaws have let go of has fallen, if it does

Grip = collections.namedtuple("Grip", "when began shut had has meant")  # a call that moved the jaws: what they held before and after it, and whether there was something to take


class Truth:
    """Keeps a record from now on. stand(), inside() and so on say how things were at a moment (s), and went() what went wrong."""

    def __init__(self, robot):
        self.bus, self.t, self.q, self.grips = robot.bus, [], [], []
        m = self.bus.m
        self.fingers = [[g for g in range(m.ngeom) if m.geom(g).name.startswith(f"finger_{side}")] for side in ("fixed", "moving")]
        self.cup = next((n for n, t in self.bus.named.items() if t.shape == "cup"), None)
        self.loose = [n for n, t in self.bus.named.items() if t.shape in ("box", "rod")]
        self.bus.watch = self.look
        for name in ("jaws", "pick"):
            setattr(robot, name, self.spied(name, getattr(robot, name)))
        self.look(None)

    def look(self, _):
        if not self.t or self.bus.clock.t - self.t[-1] > EVERY:
            self.t.append(self.bus.clock.t)
            self.q.append(np.float32(self.bus.d.qpos))

    def held(self):
        """What both fingers touch."""
        d, on = self.bus.d, [set(), set()]
        for i in range(d.ncon):
            a, b = d.contact[i].geom1, d.contact[i].geom2
            for a, b in ((a, b), (b, a)):
                for side, own in zip(on, self.fingers):
                    if a in own:
                        side.add(int(self.bus.m.geom_bodyid[b]))
        return [n for n, i in self.bus.at.items() if i in on[0] & on[1]]

    def spied(self, name, f):
        def call(_, *a, **k):
            tip, had, began = self.bus.tip(), self.held(), self.bus.clock.t
            meant = name == "pick" or bool(tip[2] < 45) and any(np.hypot(*(self.bus.place(n) - tip)[:2]) < 40 for n in self.loose)
            try:
                return f(*a, **k)
            finally:
                self.grips.append(Grip(self.bus.clock.t, began, name == "pick" or not a[0], had, self.held(), meant))
        return types.MethodType(call, self)

    def at(self, name, when):
        """Where its middle was (mm), and how it was turned."""
        i = min(np.searchsorted(self.t, when), len(self.t) - 1)
        j = self.bus.m.jnt_qposadr[self.bus.m.body_jntadr[self.bus.at[name]]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.float64(self.q[i][j + 3:j + 7]))
        return self.q[i][j:j + 3] * 1000 - self.bus.kin.origin, R.reshape(3, 3)

    def on_end(self, name, when):
        return abs(self.at(name, when)[1][2, 0]) > .94

    def stand(self, when):
        """What stands on its end, on the desk itself."""
        return [n for n in self.loose if self.on_end(n, when) and abs(self.at(n, when)[0][2] - self.bus.named[n].size[0] / 2) < 4]

    def upright(self, when):
        return bool(self.cup) and self.at(self.cup, when)[1][2, 2] > .95

    def beside(self, name, when):
        """How far its middle was from the cup's (mm)."""
        return np.hypot(*(self.at(name, when)[0] - self.at(self.cup, when)[0])[:2]) if self.cup else np.inf

    def inside(self, when):
        """What is in the cup, if that stands."""
        return [n for n in self.loose if self.beside(n, when) < 42 and self.upright(when)]

    def most(self, a, b):
        """How many stood at once, and when that was over."""
        times = np.arange(a, b, .2)
        n = [len(self.stand(s)) for s in times]
        return max(n), times[len(n) - 1 - n[::-1].index(max(n))]

    def went(self, a, b, chain=False):
        """[(when, what went wrong)] from a to b. chain: what stood is to fall in the end."""
        out, grips = [], [g for g in self.grips if a <= g.when <= b]
        for g, then in zip(grips, [*grips[1:], None]):
            things = [n for n in g.has if n != self.cup]
            out += [(g.when, "the jaws shut on nothing")] * (g.shut and g.meant and not g.had and not g.has)
            out += [(g.when, "it took hold of two at once")] * (g.shut and len(things) > 1)
            out += [(then.began, f"a {kind(n)} slipped out of the jaws") for n in g.has if g.shut and then and n not in then.had]
            for n in [] if g.shut else g.had:
                end = g.when + WAIT
                if n == self.cup:
                    out += [(end, "the cup fell over as the jaws let it go")] * (not self.upright(end))
                elif self.on_end(n, g.began):
                    out += [(end, f"a {kind(n)} fell as the jaws let it go")] * (n not in self.stand(end))
                elif self.beside(n, g.began) < 60:
                    out += [(end, f"a {kind(n)} landed beside the cup")] * (n not in self.inside(end))
        times = np.arange(a, b, .2)
        up, over = [self.stand(s) for s in times], self.most(a, b)[1] if chain else np.inf
        out += [(s, f"a {kind(n)} that stood fell") for s, was, now in zip(times, up, up[1:]) for n in was if n not in now and s < over and not any(n in g.had + g.has and g.began - 1 < s < g.when + WAIT for g in grips)]
        if self.cup:
            carried = lambda s: any(self.cup in g.has and g.began - .5 < s < next((h.when for h in grips if h.when > g.when and not h.shut), np.inf) + 1.5 for g in grips)
            out += [(s, "it pushed the cup by over 1 cm") for s in np.arange(a, b - 2, 1) if np.hypot(*(self.at(self.cup, s + 2)[0] - self.at(self.cup, s)[0])[:2]) > 10 and not any(carried(s + k) for k in (0, 1, 2))]
        return sorted(out)

    def still(self, when, file):
        """A picture of the desk at that moment, as somebody sees it who stands beside it."""
        bus, now, view = self.bus, self.bus.d.qpos.copy(), mujoco.MjvCamera()
        view.lookat[:], view.distance, view.azimuth, view.elevation = bus.kin.origin / 1000 + [.21, 0, .03], .8, 150, -32
        bus.d.qpos[:] = self.q[min(np.searchsorted(self.t, when), len(self.t) - 1)]
        mujoco.mj_forward(bus.m, bus.d)
        bus.eye.update_scene(bus.d, view, bus.glass)
        cv2.imwrite(str(file), bus.eye.render()[..., ::-1])
        bus.d.qpos[:] = now
        mujoco.mj_forward(bus.m, bus.d)
