"""What the agent's hands can do. Each skill is a generator of goals, like the ones in skills/, so it can be stopped after any
tick. One that can't do its move raises Refused before anything has moved.

    pick(a, b)     come down with a finger just outside each of the points a and b, close, lift
    place(at)      take what it holds there, lower it, let go
    push(a, b)     shut the jaws and slide them along the desk from a to b
    touch(at)      lower the shut jaws onto the desk, to find out how high it is there
    park()         out of the camera's way

Points are (x, y) mm on the desk, in the arm's work frame (kinematics.py). Hands runs the skills, on the real arm or on
table.py's.
"""
import threading
import time
from collections import deque

import numpy as np

from arm import ARM, MARGIN_DEG, half_range, read_arm, torque_on
from skills import HZ, Refused
from skills.compliant import SERVO_NM
from skills.gripper import Gripper, setup

SPEED = 40  # deg/s on average, for the joint that moves most
DOWN = 60  # mm/s
PARK = np.array([0, -75, 60, 60, 0.])  # folded back over its own base
OVER, LOW = 80, 12  # mm over the desk: where the tip travels, and where it stops to correct itself before the last bit
PRESS = 3  # mm below the desk that it aims for, so that it surely gets there. The servos give: that is about 1 N
NEAR, FAR = 5, 12  # mm between a thing and the finger that stays, and the one that closes, as they come down around it
FINGER = 1.5  # mm from the tip, the middle of the fixed finger's end, to the side that touches things
WIDEST, LEAST = 50, 3  # mm: what fits between the jaws, and what counts as holding something
BLOCKED = 12  # mm the tip hangs behind on its way down when it has landed on something, about 4 N. Friction makes it 6
BUMP = 3  # deg more than at its start that a joint is behind when the arm has run into something, about 7 N at 25 cm


class Stopped(BaseException):
    """Somebody stopped it. Not an Exception, so that a program that shrugs off its errors can't go on."""


class Bumped(Exception):
    """The arm ran into something, and holds where that was."""


def gap(steps, cal):
    """mm between the fingertips, from the gripper's encoder."""
    return 14.5 + 73 * np.radians((steps - cal.range_min) * 360 / 4096 - 10)


def steps(mm, cal):
    return min(cal.range_max, round(cal.range_min + (np.degrees((mm - 14.5) / 73) + 10) * 4096 / 360))


def turned(deg):
    """The same angle, from -180 to 180."""
    return (deg + 180) % 360 - 180


def along(deg):
    """The direction deg from x, over the desk."""
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


class Hands:
    def __init__(self, bus, kin, clock=time, watch=None):
        """Turns torque on, holding where the arm is. watch(q) is called with its readings ten times a second as it moves."""
        setup(bus)
        torque_on(bus)
        self.bus, self.kin, self.clock, self.watch = bus, kin, clock, watch
        half = np.array([half_range(bus, j) for j in ARM])
        kin.lo, kin.hi = np.maximum(kin.lo, -half), np.minimum(kin.hi, half)
        self.ends = half + MARGIN_DEG - .1  # a servo ignores goals past these
        self.grip, self.lock, self.stopped = Gripper(bus), threading.Lock(), False
        self.extra = np.zeros(5)  # deg added to every goal, from settle()
        self.desk, self.shut = np.zeros(3), 0.  # the desk's height, c0 + c1 x + c2 y, and what the jaws read shut on nothing (mm)
        self.held = None  # (mm wide, the jaws' direction), while there is something in them

    def run(self, skill):
        """Runs a skill to its end and returns what it returns. Once `stopped` is set nothing moves, until it is cleared."""
        with self.lock:
            tick, k = self.clock.perf_counter(), 0
            while not self.stopped:
                try:
                    goals = next(skill)
                except StopIteration as end:
                    return end.value
                if goals:
                    self.bus.sync_write("Goal_Position", goals)
                self.grip.tick()
                if self.watch and k % (HZ // 10) == 0:
                    self.watch(read_arm(self.bus))
                k += 1
                tick = max(tick + 1 / HZ, self.clock.perf_counter())  # a late tick isn't made up for: that would jerk the arm
                self.clock.sleep(max(0., tick - self.clock.perf_counter()))
            raise Stopped

    # --- the maths ---

    def high(self, x, y):
        """How high the desk is there (mm). The arm's idea of it: that is a few mm off, and not the same way everywhere."""
        return self.desk @ [1, x, y]

    def jaws(self, q):
        """The direction over the desk from the fixed jaw to the moving one (deg from x)."""
        self.kin.fk(q)
        x = self.kin.d.xmat[self.kin.gripper].reshape(3, 3)[:, 0]
        return np.degrees(np.arctan2(x[1], x[0]))

    def line(self, tips, turn):
        """Joint angles with the tip at each of `tips`, (x, y, mm over the desk), pointing down, the fixed jaw to the moving
        one along `turn`. Refused if the arm can't."""
        rows, q = [], None
        for x, y, z in tips:
            q = np.r_[-np.degrees(np.arctan2(y, x)), 0, 30, 60, 0] if q is None else q.copy()
            for _ in range(3 if not rows else 1):  # turning the wrist moves the tip a little, and that turns the wrist
                now = self.jaws(q)
                way = turned(self.jaws(q + [0, 0, 0, 0, 5]) - now) / 5
                q[4] = turned(q[4] + turned(turn - now) / way)
                q, off = self.kin.ik((x, y, z + self.high(x, y)), 90, q)
            if off > 2 or self.kin.pitch(q) < 60:
                raise Refused(f"out of reach: that is {np.hypot(x, y) / 10:.0f} cm from the middle of its base, and it works from about 9 to 26 cm")
            if not self.kin.lo[4] <= q[4] <= self.kin.hi[4]:
                raise Refused("the wrist can't turn that far")
            rows.append(q)
        if min(self.kin.clearance(r)[0] for r in rows) < 3:
            raise Refused("the arm would hit itself")
        return np.array(rows)

    def down(self, middle, turn, away, z):
        """Joint angles over the desk, just above z and at z, with the fixed jaw `away` mm from the middle of a thing and the
        jaws closing along turn, or the other way round if the wrist turns less for that. And which way it was."""
        ways = []
        for t in (turn, turn + 180):
            x, y = np.asarray(middle, float) - away * along(t)
            try:
                ways.append((self.line([(x, y, OVER), (x, y, z + LOW), (x, y, z - PRESS)], t), t))
            except Refused as why:
                no = why
        if not ways:
            raise no
        return min(ways, key=lambda w: abs(w[0][0, 4]))

    def goals(self, q):
        """What to ask of the servos to have the arm at q, against its own weight and friction."""
        return dict(zip(ARM, np.clip(q + self.kin.gravity(q) / SERVO_NM + self.extra, -self.ends, self.ends)))

    def at(self):
        """Where the arm means to be: its goals, less what goals() added."""
        goal = q = read_arm(self.bus, "Goal_Position") - self.extra
        for _ in range(3):
            q = goal - self.kin.gravity(q) / SERVO_NM
        return q

    def tip(self):
        """Where its encoders say the tip is (mm)."""
        return self.kin.fk(read_arm(self.bus))[0]

    # --- what the skills are made of ---

    def go(self, q, seconds=None, blocked=None):
        """Smoothly to q. blocked: on the way down, stop once the tip hangs this many mm above where it should be by now.
        Returns whether it did."""
        was, extra, sent = self.at(), self.extra, deque(maxlen=HZ // 10)
        slack = np.abs(was - read_arm(self.bus))  # friction, or what the jaws' squeeze has pushed it aside
        n = max(2, round((seconds or np.abs(q - was).max() / SPEED) * HZ))
        for s in np.linspace(0, 1, n)[1:]:
            want = was + (q - was) * (.5 - .5 * np.cos(np.pi * s))
            if not blocked:  # what settle() found was for where it was
                self.extra = extra * (1 - s)
            sent.append(want)
            yield self.goals(want)
            now = read_arm(self.bus)
            if blocked and self.kin.fk(now)[0][2] - self.kin.fk(want)[0][2] > blocked:
                yield self.goals(now)  # stop pushing
                return True
            if not blocked and min((np.abs(w - now) - slack).max() for w in sent) > BUMP:  # it runs a little late even in the free
                yield self.goals(now)
                raise Bumped("the arm ran into something on its way, and holds there")
        return False

    def settle(self, q):
        """Gets the arm nearer q than friction leaves it: asks for more by what the encoders say is missing."""
        for _ in range(4):
            yield from self.wait(.1)
            self.extra = np.clip(self.extra + q - read_arm(self.bus), -3, 3)
            yield self.goals(q)
        yield from self.wait(.1)

    def wait(self, seconds):
        for _ in range(round(seconds * HZ)):
            yield {}

    def lower(self, rows):
        """Down through the rows of down(). Returns how far over the desk the tip ended (mm), and whether something stopped it."""
        yield from self.go(rows[0])
        yield from self.settle(rows[0])
        blocked = yield from self.go(rows[1], (OVER - LOW) / DOWN, BLOCKED)
        if not blocked:
            yield from self.settle(rows[1])
            blocked = yield from self.go(rows[2], .4, BLOCKED)
        x, y, z = self.tip()
        return z - self.high(x, y), blocked

    def jaw(self, mm):
        """The jaws to mm apart, without a squeeze."""
        cal, now = self.grip.cal, self.grip.read("Present_Position")
        self.grip.closed, self.grip.squeezed = False, None
        for s in np.linspace(0, 1, HZ // 2)[1:]:
            self.grip.goal(round(now + (steps(mm, cal) - now) * s))
            yield {}

    def clamp(self):
        """Shuts the jaws hard, until they stop."""
        if not self.grip.closed:
            self.grip.toggle()
        was = np.inf
        for _ in range(10):
            yield from self.wait(.2)
            now = self.grip.read("Present_Position")
            if abs(now - was) < 3:
                break
            was = now

    def width(self):
        """How wide the thing in the jaws is (mm)."""
        return gap(self.grip.read("Present_Position"), self.grip.cal) - self.shut

    # --- the skills ---

    def pick(self, a, b, high=0):
        """high: how far over the desk to take it, for the top one of a stack. Returns how wide the thing in the jaws is (mm),
        0 for nothing, and how far over the desk the tip got (mm). If it lands on something on the way down it doesn't close,
        and comes back up."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        wide, turn = np.linalg.norm(b - a), np.degrees(np.arctan2(*(b - a)[::-1]))
        if self.held:
            raise Refused("it is holding something already: put that down first")
        if wide > WIDEST:
            raise Refused(f"those points are {wide:.0f} mm apart, and the jaws only fit around {WIDEST}")
        rows, turn = self.down((a + b) / 2, turn, wide / 2 + NEAR + FINGER, high and high + PRESS + 2)  # clear of what is under it
        yield from self.jaw(wide + NEAR + FAR)
        height, blocked = yield from self.lower(rows)
        if not blocked:
            yield from self.clamp()
        yield from self.go(rows[0], OVER / DOWN)
        wide = 0 if blocked else self.width()
        self.held = (wide, turn) if wide > LEAST else None
        return wide if self.held else 0, height

    def place(self, at, high=0, turn=None):
        """high: how far over the desk to let go, for putting it on top of something. Returns how far over the desk the tip
        was when it let go (mm)."""
        if not self.held:
            raise Refused("it isn't holding anything")
        wide, was = self.held
        if self.width() < LEAST:
            self.held = None
            raise Refused("it has lost what it was holding")
        rows, turn = self.down(at, was if turn is None else turn, wide / 2 + FINGER, high)
        height, _ = yield from self.lower(rows)
        yield from self.jaw(wide + 8)
        x, y, _ = self.tip()
        back = np.array([x, y]) - 4 * along(turn)  # the fixed finger away from it, or it would come along
        try:
            yield from self.go(self.line([(*back, max(height, 1))], turn)[0], .3)
        except Refused:
            pass
        yield from self.go(rows[0], OVER / DOWN)
        self.held = None
        return height

    def push(self, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.held:
            raise Refused("it is holding something: put that down first")
        rows, far = None, np.linalg.norm(b - a)
        for turn in np.degrees(np.arctan2(*(b - a)[::-1])) + [90, -90]:  # the jaws' flat side to the front
            try:
                way = self.line([(*a, OVER), *[(*p, 4) for p in np.linspace(a, b, max(2, round(far / 20) + 1))], (*b, OVER)], turn)
                rows = way if rows is None or abs(way[0, 4]) < abs(rows[0, 4]) else rows
            except Refused as why:
                no = why
        if rows is None:
            raise no
        yield from self.clamp()
        yield from self.go(rows[0])
        yield from self.go(rows[1], OVER / DOWN, BLOCKED)
        for q in rows[2:-1]:
            yield from self.go(q, far / len(rows[2:-1]) / DOWN)
        yield from self.go(rows[-1], OVER / DOWN)

    def touch(self, at, turn):
        """Returns the tip's place when the shut jaws came to rest on the desk, as the encoders have it."""
        rows = self.line([(*at, OVER), (*at, 25), (*at, -15)], turn)
        yield from self.go(rows[0])
        yield from self.go(rows[1], .8)
        yield from self.settle(rows[1])
        n, behind = 2 * HZ, []
        for s in np.linspace(0, 1, n)[1:]:
            want = rows[1] + (rows[2] - rows[1]) * s
            yield self.goals(want)
            behind.append(self.tip()[2] - self.kin.fk(want)[0][2])
            if len(behind) > .6 * HZ and np.mean(behind[-5:]) > np.median(behind[HZ // 3:-10]) + 3:
                break
        yield from self.wait(.2)
        return self.tip()

    def park(self):
        q, (x, y, z) = self.at(), self.tip()
        if z < OVER - 20 and np.abs(q - PARK).max() > 5:  # somebody stopped it down there: straight up first
            up, off = self.kin.ik((x, y, OVER), self.kin.pitch(q), q)
            if off < 2:
                yield from self.go(up)
        yield from self.go(np.r_[self.at()[0], PARK[1:]])  # back towards its base first: that way is free
        yield from self.go(PARK)
