"""What the agent's hands can do. Each skill is a generator of goals, like the ones in skills/, so it can be stopped after any
tick. One that can't do its move raises Refused before anything has moved. pick() also does when it comes back up with nothing, and
all of them when the jaws are stuck.

    pick(a, b)     come down with a finger just outside each of the points a and b, close, lift
    place(at)      take what it holds there, lower it, let go
    miss(a, b)     come down like that and close on nothing, for an example of what to do then
    push(a, b)     shut the jaws and slide them along the desk from a to b
    touch(at)      lower a finger onto the desk, to find out how high it is there
    led(way, done) give way to a person's hands, and remember where they took what it holds. like() says how to do it again
    drop()         let go right there, and go straight up
    loose()        the jaws the other way, after it ran into something
    reach(q)       to any pose(), also with the gripper level. sink() goes straight down from there until it meets something
    park()         out of the camera's way

Points are (x, y) mm on the desk, in the arm's work frame (kinematics.py). Hands runs the skills, on the real arm or on
table.py's.
"""
import time
from collections import deque, namedtuple
from contextlib import closing

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from arm import ARM, MARGIN_DEG, half_range, read_arm, torque_on
from eyes import level
from glide import glide
from kinematics import TIP
from plan import aimed
from skills import HZ, Refused
from skills.compliant import SERVO_NM, compliant
from skills.gripper import FULL_S, Gripper, setup

SPEED = 40  # deg/s on average, for the joint that moves most
PEAK = np.pi / 2  # times the average is how fast it goes in the middle of a move
PULL = 200  # deg/s2 at most, so that a joint that sticks doesn't spring far past where it should be
LATE = .2  # s that a reading can be behind the goals: a servo lags a little, and one that has dozed off looks where it is ten times a second
LAG, GAIN = .08, 6  # s that the arm really is behind them, and how fast a stroke makes up for friction (1/s)
DOWN = 60  # mm/s
PARK = np.array([0, -75, 60, 60, 0.])  # folded back over its own base
LIGHT = 1, 1.5  # s of full squeeze at each grip, at least and at most. With 5 s the servo was at its limit of 55 C after ten minutes, and only a cup's rim or a lid needs that much
BOARD = 0, 75, 55  # mm from the tip, along the gripper: the wrist camera's board, which the model of the arm hasn't got
CABLE = (0, 68, 46), (8, 28, 18)  # mm: where the middle of that and of the loop of its cable is, seen like that, and half of how large they are. The loop has pulled a cup over twice. None once it is taped down
UP = -40, 0, 60  # deg: lift, elbow and wrist with the tip 29 cm over the desk, to swing round over tall things
OVER, LOW = 80, 12  # mm over the desk: where the tip travels, and where it stops to correct itself before the last bit
LEVEL = 45  # mm over the desk: a level hand gets no lower
SAGS = 8  # mm that the hand hangs lower than its servos say
CLOSE = 1.5  # mm that the tip may be off once it has settled. More goes only make it wander
GENTLY, TOUCH = 25, 3  # mm/s that the jaws shut when they mustn't crush anything, and how many mm something holds them back by then: 1 mm is about 12% of the motor's load
PRESS = 3  # mm below the desk that it aims for, so that it surely gets there. The servos give: that is about 1 N
NEAR, FAR = 5, 12  # mm between a thing and the finger that stays, and the one that closes, as they come down around it
SPARE, LEAST_SPARE = 15, 2  # mm that the hand keeps from what stands if it can, and that it has to keep from that with nothing in its jaws
FINGER = 1.5  # mm from the tip, the middle of the fixed finger's end, to the side that touches things
SHUTS, FULL, GIVES = 60, 6, 5  # they feel something they don't know: at so many mm/s, at full force the motor is so many mm further behind than on nothing, and it gives way if it goes on by so many more than the fingers bend. Getting going, the motor looks like up to 4
WIDEST, LEAST = 72, 3  # mm: what fits between the jaws, and what counts as holding something
STUCK = 12  # mm the jaws are behind when they won't open. The motor's own lag makes that up to 8
BLOCKED = 15  # mm the tip hangs behind on its way down when it has landed on something. Friction alone makes that up to 9
TWIST, STUCK_AT = 40, 6  # deg/s for turning a lid, and how many deg a joint can be behind in a stroke before something must be in its way
DOZES = 1.5  # s that the servo which turns the wrist may take to start, when it has held still for long
BUMP = 3  # deg more than at its start that a joint is behind when the arm has run into something, about 7 N at 25 cm


Held = namedtuple("Held", "wide turn lifted lean askew", defaults=[0, 0])  # what is in the jaws: mm wide, their direction (deg), how far they lean, and how much further they did when they took it


class Stopped(BaseException):
    """Somebody stopped it. Not an Exception, so that a program that shrugs off its errors can't go on."""


class Bumped(BaseException):
    """The arm ran into something, and holds where that was. A program can't shrug that off either, and push on."""


class Left(BaseException):
    """Somebody wants something else now. It ended with the arm up, and with what it held still in the jaws."""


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


def about(deg):
    """A turn of deg around the vertical."""
    return Rotation.from_euler("z", deg, degrees=True)


def alongside(skill, other):
    """The first skill, with a tick of the other one in each of its own."""
    with closing(other):
        while True:
            try:
                goals = next(skill)
            except StopIteration as end:
                return end.value
            next(other, None)
            yield goals


def thin(rows, close=(3, 3, 3, .1, .1, .1)):
    """The few rows that all the others lie between, give or take `close`."""
    keep = [0, len(rows) - 1]
    while True:
        between = np.array([np.interp(np.arange(len(rows)), keep, column) for column in rows[keep].T]).T
        off = (np.abs(rows - between) / close).max(1)
        if off.max() < 1:
            return rows[keep]
        keep = sorted([*keep, off.argmax()])


class Around:
    """How near the hand, and what it holds, comes to what stands on the desk. By the convex hulls of its parts."""

    def __init__(self, kin):
        spec, box, tube = kin.drawing(), mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
        for name, kind in (("box", box), ("tube", tube), ("held", box)):
            spec.worldbody.add_geom(name=name, type=kind, size=[.01, .01, .01], contype=0, conaffinity=0)
        if CABLE:
            spec.body("gripper").add_geom(name="cable", type=box, pos=TIP + np.array(CABLE[0]) / 1000, size=np.array(CABLE[1]) / 1000, contype=0, conaffinity=0)
        self.kin, self.m = kin, spec.compile()
        self.d = mujoco.MjData(self.m)
        self.box, self.tube, self.held = [self.m.geom(name).id for name in ("box", "tube", "held")]
        self.astray = lambda: 0.  # how much further out than it thinks the level hand is, see Desk.astray()
        self.parts = [g for g in range(self.m.ngeom) if self.m.geom_contype[g] and self.m.body(self.m.geom_bodyid[g]).name in ("wrist", "gripper", "moving_jaw_so101_v1")] + ([self.m.geom("cable").id] if CABLE else [])

    def there(self, q, t):
        """Where the hand, at q, has to think that this thing of the list is, given like for near()."""
        return aimed(*t[:2], 90 - self.kin.pitch(q), t[6] < t[4], self.astray())

    def near(self, q, wide, things, load):
        """mm from the hand at q, its jaws `wide` mm apart, to each of these things: (x, y, z of its foot, turn, long, wide, high, is it round) by the list. Below 0 if it is in it.
        load: how large that is what it holds: across the jaws, to the camera's side, and along the fingers, and how far its middle is to the camera's side."""
        m, d = self.m, self.d
        d.qpos[self.kin.qadr], d.qpos[m.joint("gripper").qposadr[0]] = np.radians(np.asarray(q, float)[:5] + self.kin.offsets), (wide - 14.5) / 73
        mujoco.mj_kinematics(m, d)
        parts, R = self.parts, d.xmat[self.kin.gripper].reshape(3, 3)
        if load:
            m.geom_size[self.held], d.geom_xmat[self.held] = np.array(load[:3]) / 2000, R.ravel()
            d.geom_xpos[self.held] = d.xpos[self.kin.gripper] + R @ (TIP + np.array([load[0] / 2 + FINGER, load[3], 0]) / 1000)
            parts = [*parts, self.held]
        out = []
        for t in things:
            (x, y), (z, turn, long, broad, high, is_round) = self.there(q, t), t[2:]
            g, a = self.tube if is_round else self.box, np.radians(turn)
            m.geom_size[g] = np.array([long / 2, high / 2, 0] if is_round else [long / 2, broad / 2, high / 2]) / 1000
            d.geom_xpos[g] = (np.array([x, y, z + high / 2]) + self.kin.origin) / 1000
            d.geom_xmat[g] = [np.cos(a), -np.sin(a), 0, np.sin(a), np.cos(a), 0, 0, 0, 1]
            out.append(min(mujoco.mj_geomDistance(m, d, p, g, .05, None) for p in parts) * 1000)
        return out


class Hands:
    def __init__(self, bus, kin, clock=time, watch=None):
        """Turns torque on, holding where the arm is. watch(q) is called with its readings ten times a second as it moves."""
        setup(bus)
        torque_on(bus)
        self.bus, self.kin, self.clock, self.watch = bus, kin, clock, watch
        self.passes = lambda q: None  # the same for whoever keeps the list of the desk
        self.tape = None  # called after every tick, while vla/demo.py records
        half = np.array([half_range(bus, j) for j in ARM])
        kin.lo, kin.hi = np.maximum(kin.lo, -half), np.minimum(kin.hi, half)
        self.ends = half + MARGIN_DEG - .1  # a servo ignores goals past these
        self.behind = 3.2  # mm: how far the jaws' motor is behind on nothing, as firm() shuts them. It finds that out as it goes
        self.grip, self.stopped, self.enough = Gripper(bus), False, False  # enough: end the program as soon as the arm is up
        self.extra = np.zeros(5)  # deg added to every goal, from settle()
        self.desk, self.shut = np.zeros(3), 0.  # the desk's height, for level(), and what the jaws read shut on nothing (mm)
        self.knows = lambda: None  # says whether what is between the jaws is "hard" or "soft", None if nobody knows
        self.gave = False  # whether what they have shut on last gave way
        self.bend = 0.  # mm that the fingers give as they squeeze something. In simulation they don't
        self.held, self.wide = None, 0  # or a Held, and how wide the last thing was that it held (mm)
        self.opening = False  # the jaws may still have hold of something thin then, like the rim of a cup
        self.thin = False  # they have shut on that. They can't feel it, so only the program knows
        self.told = 0  # deg: the tilt that a program has asked for last
        self.trail, self.taken = deque(maxlen=12), None  # its readings of the last second, and those when the jaws shut
        self.home = PARK  # where park() goes
        self.low = -np.inf  # mm: how far down the tip has been since the last clear look at the desk
        self.runs = 0  # how many moves it has made, of the jaws too
        self.moments = []  # when the jaws began to close on something, or to let go of it, for whoever wants to see how that went: (time.monotonic(), what)
        self.pace = 1.  # 2: everything in half the time
        self.up = []  # the way up from what it has just taken or let go of, while it is still down there: the next move begins with that
        self.clear = lambda x, y, z: True  # may the tip be there, z over the desk? names.py knows what is tall
        self.around, self.standing = Around(kin), lambda: ({}, None)  # what stands on the desk, by its number, and how large that is what it holds: see Around.near()

    def run(self, skill):
        """Runs a skill to its end and returns what it returns. Once `stopped` is set nothing moves, until it is cleared. Refused as soon as it has lost what it
        held."""
        if limp := [m for m, on in self.bus.sync_read("Torque_Enable", num_retry=3).items() if not on]:
            raise Refused(f"{', '.join(limp)} has let go or lost power: hold the arm up and start the server again")
        self.runs, self.opening = self.runs + 1, False
        tick, k, lost = self.clock.perf_counter(), 0, 0
        while not self.stopped:
            if self.enough and not self.opening and self.tip()[2] > OVER - 20 and (self.held or not self.grip.closed or self.width() < LEAST):  # not with the fingers down among the things
                skill.close()
                raise Left
            try:
                goals = next(skill)
            except StopIteration as end:
                return end.value
            if goals:
                self.bus.sync_write("Goal_Position", goals)
            self.grip.tick()
            if k % (HZ // 10) == 0:
                lost = lost + 1 if self.held and self.grip.closed and self.width() < LEAST and not self.thin else 0
                if lost > 1:
                    self.held = None
                    skill.close()
                    raise Refused("it has slipped out of the jaws on the way")
                self.trail.append(read_arm(self.bus))
                if self.watch:
                    self.watch(self.trail[-1])
                self.passes(self.trail[-1])
            if self.tape:
                self.tape()
            k += 1
            tick = max(tick + 1 / HZ, self.clock.perf_counter())  # a late tick isn't made up for: that would jerk the arm
            self.clock.sleep(max(0., tick - self.clock.perf_counter()))
        self.extra = np.zeros(5)
        self.bus.sync_write("Goal_Position", self.goals(read_arm(self.bus)))  # or it would go on to its last goal, and go on pushing
        if self.grip.closed and not self.held:
            self.grip.toggle()  # the jaws open, or they would go on shutting, on a finger too
        skill.close()  # it can have a last thing to do, like letting go of a key
        raise Stopped

    # --- the maths ---

    def high(self, x, y):
        """How high the desk is there (mm). The arm's idea of it: that is a few mm off, and not the same way everywhere."""
        return level(self.desk, x, y)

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
            q = np.r_[-np.degrees(np.arctan2(y, x)), (5, 0, 90, 0) if q is None else q[1:]]
            for _ in range(3 if not rows else 1):  # turning the wrist moves the tip a little, and that turns the wrist
                now = self.jaws(q)
                way = turned(self.jaws(q + [0, 0, 0, 0, 5]) - now) / 5
                q[4] = turned(q[4] + turned(turn - now) / way)
                q, off = self.kin.ik((x, y, z + self.high(x, y)), 90, q)
            if off > 2 or self.kin.pitch(q) < 60:
                raise Refused(self.beyond(x, y))
            if not self.kin.lo[4] <= q[4] <= self.kin.hi[4]:
                raise Refused(f"the wrist can't turn that far: it would be at {q[4]:.0f} deg, and it goes from {self.kin.lo[4]:.0f} to {self.kin.hi[4]:.0f}")
            rows.append(q)
        if min(self.kin.clearance(r)[0] for r in rows) < 3:
            raise Refused("the arm would hit itself")
        return np.array(rows)

    def beyond(self, x, y):
        """Why the fingertip can't get to (x, y): how far that is, and how far round, next to what the arm can do."""
        way = np.degrees(np.arctan2(y, x))
        return (f"out of reach: a fingertip would have to go {np.hypot(x, y) / 10:.0f} cm out and {abs(way):.0f} deg to the arm's {'left' if way > 0 else 'right'}. "
                f"Pointing down it gets from 11 to 33 cm out, and its base turns {-self.kin.lo[0]:.0f} deg to the left and {self.kin.hi[0]:.0f} to the right")

    def either(self, tips, turn, free=-50, exact=False):
        """line() with the jaws along turn or, unless `exact`, the other way round, whichever leaves the wrist nearer to `free` (deg): around -50 a
        camera on it stays clear of the shoulder. And which way that was. tips(t): where the tip goes if it is t."""
        ways = []
        for t in (turn,) if exact else (turn, turn + 180):
            try:
                ways.append((self.line(tips(t), t), t))
            except Refused as why:
                no = why
        if not ways:
            raise no
        return min(ways, key=lambda w: abs(w[0][0, 4] - free))

    def down(self, middle, turn, away, z, exact=False, lean=0, low=LOW):
        """either() for a way down: over the desk, `low` above z and at z, with the fixed jaw `away` mm from the middle of a thing. lean: how far the gripper is
        tilted (deg), for what stands. Then the jaws close level with the desk, across the way there, and turn doesn't count."""
        if lean:
            rows = np.array([self.pose(middle, h, lean, -90, 2 * (away - FINGER)) for h in (OVER + z, z + low, z)])
            return rows, self.jaws(rows[2])

        def tips(t, over=OVER):
            x, y = np.asarray(middle, float) - away * along(t)
            return (x, y, over + z), (x, y, z + low), (x, y, z - PRESS)  # what it holds that far up hangs lower
        try:
            return self.either(tips, turn, exact=exact)
        except Refused:  # near its base it can't get that high over a stack
            return self.either(lambda t: tips(t, OVER / 2), turn, exact=exact)

    def pose(self, at, high, tilt, roll, wide):
        """Joint angles with the middle between the fingertips, `wide` mm apart, at `at` and `high` over the desk. tilt: how far from straight down to straight
        ahead (deg). roll: the wrist's. At -90 the jaws close level with the desk, whatever the tilt."""
        if not self.kin.lo[4] <= roll <= self.kin.hi[4]:
            raise Refused(f"the wrist only turns from {self.kin.lo[4]:.0f} to {self.kin.hi[4]:.0f}, and not to {roll:.0f}")
        q = self.posed(at, high, tilt, roll, wide)
        if q is None:
            tip = at - (wide / 2 + FINGER) * along(roll + np.degrees(np.arctan2(*at[::-1])))  # where the finger that stays still would be, pointing down
            turns = self.kin.lo[0] + 2 < -np.degrees(np.arctan2(*tip[::-1])) < self.kin.hi[0] - 2
            lower = next((z for z in range(int(high) // 10 * 10 - 10, 30, -10) if self.posed(at, z, tilt, roll, wide) is not None), 0) if turns else 0
            raise Refused(f"it can't get to ({at[0]:.0f}, {at[1]:.0f}, {high:.0f}) with the gripper tilted by {tilt:.0f} deg: " + (f"there it gets up to z {lower}" if lower else self.beyond(*tip)))
        if why := self.hits(q):
            raise Refused(f"{why} at ({at[0]:.0f}, {at[1]:.0f}, {high:.0f}), tilted by {tilt:.0f} deg")
        return q

    def posed(self, at, high, tilt, roll, wide):
        """pose() as far as the joints allow it, or None."""
        (x, y), ways = at, []
        for bend in ((0, 60, -60), (0, 0, 90)) if tilt else ((0, 0, 90),):
            q = np.r_[-np.degrees(np.arctan2(y, x)), bend, roll]
            for _ in range(4):
                self.kin.fk(q)
                was, (q, off) = q, self.kin.ik((x, y, high + self.high(x, y)) - (wide / 2 + FINGER) * self.turn()[:, 0], 90 - tilt, q)
                if np.abs(q - was).max() < .05:
                    break
            ways.append((off > 2, abs(self.kin.pitch(q) - 90 + tilt), q))
            if off < 2 and ways[-1][1] < .1:  # it can't get any better
                break
        far, off, q = min(ways, key=lambda w: w[:2])
        return None if far or off > (8 if tilt else 30) else q  # it needn't be quite straight down

    def tilted(self, at, tilt, roll, wide):
        """That tilt, for what it holds instead of for the hand: a thing that it took askew would stand askew. As much of that as it can keep down to LEVEL."""
        for more in np.linspace(self.held.askew, 0, 5)[:-1] if tilt and self.held else ():
            q = self.posed(at, LEVEL, tilt + more, roll, wide)
            if q is not None and abs(self.kin.pitch(q) - 90 + tilt + more) < 1 and not self.hits(q):
                return tilt + more
        return tilt

    def hangs(self, at, tilt, roll, wide):
        """How much higher the moving finger's tip is than the other's (mm) with the hand down there and something that wide between them. That finger swings on an arc,
        and far out the hand leans: then it closes over a flat thing instead of on it."""
        q = self.posed(np.asarray(at, float), 2, tilt, roll, wide)
        return np.inf if q is None else float(self.across(q, wide)[2])

    def across(self, q, wide):
        """At q, how far the moving finger's tip is from the other one's (x, y, z mm) with something that wide between them."""
        kin, jaw = self.kin, self.kin.m.joint("gripper").qposadr[0]
        kin.fk(q)
        tip, body, was, ends = kin.d.xpos[kin.gripper] + kin.d.xmat[kin.gripper].reshape(3, 3) @ TIP, kin.m.body("moving_jaw_so101_v1").id, kin.d.qpos[jaw], []
        for mm in (0, wide):  # shut, the two tips meet
            kin.d.qpos[jaw] = (mm - 14.5) / 73
            mujoco.mj_kinematics(kin.m, kin.d)
            ends.append((kin.d.xpos[body].copy(), kin.d.xmat[body].reshape(3, 3).copy()))
        kin.d.qpos[jaw] = was
        (a, A), (b, B) = ends
        return (b + B @ A.T @ (tip - a) - tip) * 1000

    def slant(self, was, to, wide):
        """How askew (deg) a flat thing that it takes there would stand up over there. From 28 cm out on the hand can't point straight down, so it takes it askew, and it
        can't make up for that everywhere."""
        q = self.posed(np.asarray(was, float), 2, 0, -90, wide)
        askew = 0 if q is None else max(0, 90 - self.kin.pitch(q))
        for more in np.linspace(askew, 0, 6)[:-1]:
            q = self.posed(np.asarray(to, float), LEVEL, 90 + more, -90, wide)
            if q is not None and abs(self.kin.pitch(q) + more) < 1 and not self.hits(q):
                return askew - more
        return askew

    def turn(self):
        """How the gripper is turned, after a kin.fk(). Its columns: the way the jaws close, the side with the wrist's camera, and back up the fingers."""
        return self.kin.d.xmat[self.kin.gripper].reshape(3, 3).copy()

    def hits(self, q):
        """What the arm itself would run into there, if anything."""
        apart, low = self.kin.clearance(q)
        board = (self.kin.fk(q)[0] + self.turn() @ BOARD)[2] - 25
        return "the arm would hit itself" if apart < 3 else "the gripper would hit the desk" if min(low, board) < -2 * PRESS else ""

    def goals(self, q):
        """What to ask of the servos to have the arm at q, against its own weight and friction."""
        self.low = min(self.low, self.kin.fk(q)[0][2])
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

    def go(self, q, seconds=None, blocked=None, speed=SPEED, keep=False, over=(), trim=0, bump=BUMP):
        """Smoothly to q, or through several of them, and past `over` before that. blocked: on the way down from there, stop once the tip hangs this many mm
        above where it should be by now. Returns whether it did. keep: what settle() found also holds where this goes. trim: it asks for up to so many deg more by
        what friction leaves missing on the way. That is also how hard it pushes on what it touches."""
        was, extra, sent = self.at(), self.extra, deque(maxlen=round(LATE * HZ))
        slack = np.abs(was - read_arm(self.bus))  # friction, or what the jaws' squeeze has pushed it aside
        over, self.up = [*self.up, *over], []
        rows = np.vstack([was, *over, q])
        if seconds:
            far = np.r_[0, np.cumsum(np.abs(np.diff(rows, axis=0)).max(1))]  # deg
            s = np.linspace(0, 1, max(2, round(seconds / self.pace * HZ)))[1:]
            shares, down = np.array([np.interp(far[-1] * (.5 - .5 * np.cos(np.pi * s)), far, one) for one in np.eye(len(rows))]).T, 0
        else:
            falls = self.kin.fk(rows[-2])[0][2] - self.kin.fk(rows[-1])[0][2] if blocked else 0  # mm
            shares, turns = glide(rows, speed * PEAK * self.pace, PULL * self.pace ** 2, falls / (DOWN * PEAK * self.pace))
            down = turns[len(over)]
        for k, share in enumerate(shares):
            if not keep:
                self.extra = extra * (1 - (k + 1) / len(shares))
            sent.append(share @ rows)
            yield self.goals(sent[-1])
            now, landing = read_arm(self.bus), blocked and k >= down
            if trim:
                self.extra = np.clip(self.extra + (sent[-min(len(sent), round(LAG * HZ))] - now) * GAIN / HZ, -trim, trim)
            if landing and self.kin.fk(now)[0][2] - max(self.kin.fk(w + self.extra)[0][2] for w in sent) > blocked:
                yield self.goals(now)  # stop pushing
                return True
            way = np.sign(sent[-1] - sent[0])  # ahead is fine: a joint that has stood still starts with a jump
            behind = lambda: np.where(way, (np.array(sent) - now) * way, np.abs(np.array(sent) - now)).min(0) - slack
            for _ in range(round(DOZES * HZ)):
                if landing or behind().max() <= bump or behind().argmax() != 4 or abs(now[4] - was[4]) > 1:
                    break
                yield self.goals(sent[-1])  # only the wrist's turn hasn't begun: the rest waits for it
                now = read_arm(self.bus)
            if not landing and behind().max() > bump:
                yield self.goals(now)
                raise Bumped("the arm ran into something on its way, and holds there")
        return False

    def way(self, was, q, must=False):
        """From one place over the desk to another: straight there, or a bit up first, or else up, round and down again, or straight up from between things that stand close and straight
        down again, or both of that. The first of them on which it wouldn't run into itself or the desk, and wouldn't knock anything over, or come near it if that can be helped. Refused if
        something is in all of these ways, unless it must."""
        over, clear, tight, knocks, tall = [np.r_[was[0], UP, was[4]], np.r_[q[0], UP, q[4]], q], [], [], None, ""
        up, down = self.column(was), [*self.column(q)[::-1], q]
        for way in ([q], [*up[:3], q], over, [*up, *down], [*up, *over[:2], *down]):
            tips = [self.kin.fk(p)[0].copy() for a, b in zip([was, *way], way) for p in np.linspace(a, b, 15)]
            ends = np.array([tips[0], tips[-1]])[:, :2]  # they are fine, and so is straight up from there: it is there, and it was or can be there
            if at := next(((x, y) for x, y, z in tips[3:-3] if not self.clear(x, y, z - self.high(x, y)) and np.linalg.norm(ends - (x, y), axis=1).min() >= 10), None):
                tall = f"something tall is in the way near ({at[0]:.0f}, {at[1]:.0f})"
            else:
                if self.in_the_way([was, *way]):
                    clear.append(way)
                    continue
                n, near = self.knocks([was, *way])
                if not near:
                    return way
                knocks = n or knocks
                tight += [way] * (not n)
        if tight:
            return tight[0]
        if must or clear and not knocks:
            return [*clear, over][0]
        raise Refused(f"on the way there the hand would knock against number {knocks}" if knocks else tall or "something is in the way")

    def knocks(self, rows):
        """The number of what the hand would knock against from one of these poses to the next, if anything, and whether it comes within SPARE mm of something. It may come as near to that as it is
        at the first and the last, but see beside()."""
        things, load = self.standing()
        if not things:
            return None, False
        near, beside = self.apart(rows, max(0, self.width()), things, load), self.beside(rows[-1])
        ends = np.minimum(near[0], near[-1]) - 3
        for n, first, last, least, end in zip(things, near[0], near[-1], near.min(0), ends):
            if least < min(end, 0) or n == beside and last < first - 3:
                return n, True
        return None, (near.min(0) < np.minimum(ends, SPARE)).any()

    def beside(self, q, wide=None, spare=LEAST_SPARE):
        """The number of what stands within `spare` mm of the empty hand at q, if anything: the list has it some mm off, and it falls over at a touch. Not what the hand goes there to take."""
        things = {n: t for n, t in self.standing()[0].items() if not t[7]}
        if self.held or not things:
            return None
        wide = max(0, self.width() if wide is None else wide)
        middle = self.kin.fk(q)[0] + (wide / 2 + FINGER) * self.turn()[:, 0]
        near = self.apart([q, q], wide, things, None)[0]
        return next((n for (n, t), mm in zip(things.items(), near) if mm < spare and np.hypot(*self.around.there(q, t) - middle[:2]) > 15), None)

    def apart(self, rows, wide, things, load):
        """How near the hand comes to each of these things (mm, up to 50), at many places from one of these poses to the next. wide, load: see Around.near()."""
        poses = [rows[0], *[p for a, b in zip(rows, rows[1:]) for p in np.linspace(a, b, int(np.abs(np.subtract(b, a)).max() / 3) + 2)[1:]]]
        return np.array([self.around.near(q, wide, [(*t[:6], t[6] + SAGS, t[7]) for t in things.values()], load) for q in poses])

    def in_the_way(self, rows):
        """What the arm itself would run into from one of these poses to the next, if anything. Where it is already, it may leave."""
        there = [self.hits(p) for a, b in zip(rows, rows[1:]) for p in np.linspace(a, b, 12)[2:]]
        while there and there[0] and self.hits(rows[0]):
            there.pop(0)
        return next(filter(None, there), "")

    def column(self, q):
        """The poses straight up from there, until it is over all that may stand on the desk or can't go further."""
        rows, (x, y, z) = [], self.kin.fk(q)[0]
        for up in np.arange(z + 25, 2 * OVER + 10, 25):
            q, off = self.kin.ik((x, y, up), self.kin.pitch(q), q)
            if off > 2:
                break
            rows.append(q)
        return rows

    def here(self):
        """Where its next move sets out from."""
        return self.up[-1] if self.up else self.at()

    def rise(self):
        if self.up:
            yield from self.go(self.up.pop())  # past the others

    def settle(self, q, blocked=None):
        """Gets the arm nearer q than friction leaves it: asks for more by what the encoders say is missing. blocked: if the tip is still that
        many mm too high at the end, something is under it. Not before: it springs back by some mm when it stops. Then it stops pushing, and returns True."""
        yield from self.wait(LAG * (self.pace - 1))  # at 2 it is only now where go() has sent it. At 1 a wait makes it worse: once it stands still, friction holds it
        for i in range(5):
            now = read_arm(self.bus)
            off = self.kin.fk(now)[0] - self.kin.fk(q)[0]
            if np.linalg.norm(off) < CLOSE:
                return False
            if blocked and i > 3 and off[2] > blocked:
                self.extra = np.zeros(5)
                yield self.goals(now)
                return True
            self.extra = np.clip(self.extra + q - now, -3, 3)
            yield self.goals(q)
            yield from self.wait(.1)

    def wait(self, seconds):
        for _ in range(round(seconds * HZ)):
            yield {}

    def lower(self, rows, again=None):
        """Down through the rows of down(). again(): asked for better ones at the first. Returns how far over the desk the tip ended (mm), and whether
        something stopped it."""
        way = self.way(self.here(), rows[0])
        if again:
            yield from self.go(way)
            yield from self.settle(rows[0])
            rows[:] = again()
            way = rows[:1]
        blocked = yield from self.go(rows[1], blocked=BLOCKED, over=way)
        if not blocked:
            blocked = yield from self.settle(rows[1], 3)
        if not blocked:
            fall = self.kin.fk(rows[1])[0][2] - self.kin.fk(rows[2])[0][2]
            blocked = yield from self.go(rows[2], max(.4, fall / DOWN), BLOCKED - 3, keep=True)  # or it wouldn't notice thin things
        x, y, z = self.tip()
        return z - self.high(x, y), blocked

    def jaw(self, mm):
        """The jaws to mm apart, without a squeeze. Returns once they are nearly there, or after a moment if something holds them back a little."""
        cal, now = self.grip.cal, self.grip.read("Present_Position")
        if self.held:
            self.moments.append((time.monotonic(), "let go"))
        self.grip.closed, self.grip.squeezed, self.opening, self.thin = False, None, True, False
        for goal in np.linspace(now, steps(mm, cal), max(2, round(abs(mm - gap(now, cal)))))[1:]:  # a mm a tick at any pace: the motor isn't faster
            self.grip.goal(round(goal))
            yield {}
        self.opening = False
        for k in range(HZ // 2):  # the motor lags behind, and more on a long way
            if mm - gap(now := self.grip.read("Present_Position"), cal) < (5 if k < HZ // 5 else STUCK):
                return
            yield {}
        self.grip.goal(now)  # or it would push on, and burn
        raise Refused("the jaws are stuck: somebody has to pull them apart")

    def squeeze(self, thin=False):
        """Lets the jaws shut hard on what is between them. On nothing they only just press: shut too far, the finger has jammed in its socket. thin: there is
        something, but not much more than nothing."""
        self.thin, self.grip.least = thin, steps(self.shut - (4 if thin else 1), self.grip.cal)
        self.grip.full = FULL_S if thin else LIGHT
        self.grip.toggle()

    def firm(self):
        """Shuts the jaws at a steady pace until they press with nearly all they have, and feels how far what is between them gives way. Returns False if that is further than the fingers bend, and stops there:
        a cup held out to 8 mm, and cracked at 13. They have met something when they get slower than that pace. As soon as they are as fast again it hasn't pushed back any harder: it has only turned until it
        lies flat between them. And slower with the motor no further behind than on nothing, it is only getting going."""
        now = lambda: gap(self.grip.read("Present_Position"), self.grip.cal)
        start, was = now(), 0
        while start > was + .2:  # they may still be opening
            yield {}
            start, was = now(), start
        began, met, seen = self.clock.perf_counter(), None, deque(maxlen=HZ // 20)
        going = False  # it takes the motor a moment
        while (goal := start - SHUTS * (self.clock.perf_counter() - began)) > self.shut - 1:
            self.grip.goal(steps(goal, self.grip.cal))
            yield {}
            seen.append((self.clock.perf_counter(), now(), goal))
            (t0, was, _), (t1, at, _) = seen[0], seen[-1]
            pace = (was - at) / max(t1 - t0, 1e-3) / SHUTS
            going = going or pace > .9 or t1 - began > .2
            if len(seen) < seen.maxlen or not going:
                continue
            push = at - goal - self.behind
            if .95 < pace < 1.1:
                self.behind += .1 * push
            if pace > .95 or met is None and (pace > .88 or push < .5):
                met = None
                continue
            met = met or was
            if met - at - max(push, 0) * self.bend / FULL > GIVES:
                return False
            if push > FULL:
                break
        return True

    def clamp(self, gently=False, thin=False):
        """squeeze(), until they stop. gently: shuts them slowly until something holds them back a little, and squeezes no more than that. What is soft always gets that, and what nobody knows is felt first."""
        again = self.grip.closed and self.grip.gentle  # they hold something soft. Or it has slipped out, and they stand open where it was
        if again:
            self.gave, gently = False, True
        elif not self.grip.closed:
            self.moments.append((time.monotonic(), "closed"))
            self.taken = read_arm(self.bus)
            how = "hard" if thin else "soft" if gently else self.knows()
            gently = how == "soft"
            self.gave = how is None and not (yield from self.firm())
            if self.gave:
                self.grip.least = steps(self.shut - 1, self.grip.cal)
                self.grip.hold()
                yield from self.wait(.2)
                return
        if gently and (again or not self.grip.closed):
            goal, late = gap(self.grip.read("Present_Position"), self.grip.cal), 0
            while late < HZ // 10 and goal > self.shut - 1:
                goal -= GENTLY / HZ
                self.grip.goal(steps(goal, self.grip.cal))
                yield {}
                late = late + 1 if gap(self.grip.read("Present_Position"), self.grip.cal) > goal + TOUCH else 0
            self.grip.least = steps(self.shut - 1, self.grip.cal)
            self.grip.hold()
            yield from self.wait(.2)
            return
        if not self.grip.closed:
            self.squeeze(thin)
        seen = deque(maxlen=HZ // 10)
        for k in range(2 * HZ):
            seen.append(self.grip.read("Present_Position"))
            if k > HZ // 5 and abs(seen[0] - seen[-1]) < 3:  # they take a moment to get going
                break
            yield {}

    def meet(self):
        """Shuts the jaws on nothing, a mm at a time, until they only just press on each other. Returns what they read there."""
        for mm in range(8, -15, -1):
            yield from self.jaw(mm)
            yield from self.wait(.5)
            now = gap(self.grip.read("Present_Position"), self.grip.cal)
            if now > mm + 2:
                break
        return now

    def width(self):
        """How wide the thing in the jaws is (mm)."""
        wide = gap(self.grip.read("Present_Position"), self.grip.cal) - self.shut
        return wide + self.bend if wide > LEAST else wide

    def holding(self):
        """What it holds, or None. It feels for that, since a thing can slip out, and a stop or a bump can come before it knows."""
        wide = self.width()
        if not self.grip.closed or wide < LEAST and not self.thin:
            self.held = None
        elif not self.held:
            self.held, self.wide = Held(wide, self.jaws(read_arm(self.bus)), True, 0, max(0, 90 - self.kin.pitch(self.taken) - self.told)), wide
        return self.held

    # --- the skills ---

    def pick(self, a, b, high=0, lift=True, closer=None, lean=0, stay=False, top=0, gently=False):
        """high: how far over the desk to take it, for the top one of a stack. lift=False: only take hold of it, for a handle. closer(): asked over the
        thing, how far it is from where it was thought to be. lean: see down(). stay: leave the way up to the next move, that flows on from it then. top: how
        high the thing reaches over the desk. gently: see clamp(). Returns how wide the thing in the jaws is (mm)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        wide = np.linalg.norm(b - a)
        if self.holding():
            raise Refused("it is holding something already: put that down first")
        if wide > WIDEST:
            raise Refused(f"those points are {wide:.0f} mm apart, and the jaws only fit around {WIDEST}")
        middle, away, up = (a + b) / 2, wide / 2 + NEAR + FINGER, high and high + PRESS + 4  # clear of what is under it: the finger that closes swings 2 mm lower
        low = max(LOW, top + 3 - up)  # it corrects itself before the fingers are down beside the thing
        rows, turn = self.down(middle, np.degrees(np.arctan2(*(b - a)[::-1])), away, up, lean=lean, low=low)
        again = closer and (lambda: self.down(middle + closer(), turn, away, up, True, lean, low)[0])
        yield from self.rise()  # the jaws mustn't move with the last thing still between them
        height, blocked = yield from alongside(self.lower(rows, again), self.jaw(wide + NEAR + FAR))  # they are open long before it is down
        if not blocked:
            yield from self.clamp(gently)
        askew = 90 - lean - self.kin.pitch(read_arm(self.bus))  # from 28 cm on the hand can't point straight down
        self.up = [rows[0]] if lift or blocked or self.width() < LEAST else []
        if not stay:
            yield from self.rise()
        if blocked:
            raise Refused(f"pick: a finger came down on something {height:.0f} mm over the desk, so it didn't close them")
        if (wide := self.width()) < LEAST:
            raise Refused(f"pick: the jaws shut on nothing, {max(0, height):.0f} mm over the desk")
        self.held = Held(wide, turn, lift, lean, askew)  # only now: on a stop before this the jaws open
        return wide

    def miss(self, a, b, to=None):
        """Comes down as pick() does, shuts the jaws on nothing and stays there, or goes on over `to` like that: for an example of what to do then."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        wide = np.linalg.norm(b - a)
        middle = (a + b) / 2
        rows, turn = self.down(middle, np.degrees(np.arctan2(*(b - a)[::-1])), wide / 2 + NEAR + FINGER, 0)
        yield from self.jaw(min(wide, WIDEST) + NEAR + FAR)
        yield from self.lower(rows)
        yield from self.clamp()
        if to is not None:
            yield from self.go(rows[0], OVER / DOWN)
            turn += np.degrees(np.arctan2(to[1], to[0]) - np.arctan2(middle[1], middle[0]))  # the wrist as it is
            yield from self.go(self.down(to, turn, FINGER, 0)[0][0])

    def place(self, at, high=0, turn=None, stay=False):
        """high: how far over the desk to let go, for putting it on top of something. turn: how far to turn it (deg). Without that it comes
        down as it was or half way round, whichever suits the wrist. stay: see pick(). Returns how far over the desk the tip was when it let go (mm)."""
        if not self.holding():
            raise Refused("it isn't holding anything")
        wide, was, _, lean, _ = self.held
        high = high - PRESS if lean else high and high + 2  # what stands has to stand firmly before they open, and on a stack they mustn't shove what is under it
        rows, turn = self.down(at, was + (turn or 0), wide / 2 + FINGER, high, turn is not None, lean)
        height, _ = yield from self.lower(rows)
        lost = not self.holding()
        yield from self.jaw(wide + 8)
        self.held = None
        x, y, _ = self.tip()
        back = np.array([x, y]) - 4 * along(turn)  # the fixed finger away from it, or it would come along
        try:
            self.up = [self.pose(at, height, lean, -90, wide + 8) if lean else self.line([(*back, max(height, 1))], turn)[0]]
        except Refused:
            pass
        self.up += [rows[0]]
        if not stay:
            yield from self.rise()
        if lost:
            raise Refused("it lost what it was holding on the way there")
        return height

    def push(self, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.holding():
            raise Refused("it is holding something: put that down first")
        far = np.linalg.norm(b - a)
        tips = [(*a, OVER), *[(*p, 4) for p in np.linspace(a, b, max(2, round(far / 20) + 1))], (*b, OVER)]
        rows, _ = self.either(lambda t: tips, np.degrees(np.arctan2(*(b - a)[::-1])) - 90)  # the jaws' flat side to the front
        yield from self.clamp()
        yield from self.go(rows[0])
        yield from self.go(rows[1], OVER / DOWN, BLOCKED)
        for q in rows[2:-1]:
            yield from self.go(q, far / len(rows[2:-1]) / DOWN)
        yield from self.go(rows[-1], OVER / DOWN)

    # --- a move that a person shows it. What is kept is where the thing in the jaws went and how it turned, from where it was
    # picked up, with `way` (deg from x) for straight ahead. So it can be done again wherever the next one is ---

    def grasp(self, q):
        """At q, the middle of what it holds (mm), and how the gripper is turned."""
        tip, R = self.kin.fk(q)[0], self.turn()
        return tip + ((self.held.wide if self.held else 0) / 2 + FINGER) * R[:, 0], Rotation.from_matrix(R)

    def led(self, way, done):
        """Gives way to a person's hands until done(). Returns the move they made: rows of mm and of a rotation vector."""
        back, rows = about(-way), []
        p0, R0 = self.grasp(read_arm(self.bus))
        for goals in compliant(self.bus, self.kin):
            yield goals
            p, R = self.grasp(read_arm(self.bus))
            rows.append(np.r_[back.apply(p - p0), back.apply((R * R0.inv()).as_rotvec())])
            if done():
                return thin(np.array(rows))

    def like(self, move, way):
        """That move from here: joint angles for go(), and where they take the thing (mm). Refused if the arm can't do it."""
        out, q = about(way), read_arm(self.bus)
        (p0, R0), rows, points = self.grasp(q), [], []
        for row in np.asarray(move, float):
            to, R = p0 + out.apply(row[:3]), Rotation.from_rotvec(out.apply(row[3:])) * R0

            def off(x):
                p, now = self.grasp(x)
                return np.r_[p - to, 5 * (now * R.inv()).as_rotvec()]  # five joints can't do both: 1 mm counts as much as 11 deg
            q = least_squares(off, np.clip(q, self.kin.lo, self.kin.hi), bounds=(self.kin.lo, self.kin.hi)).x
            mm, deg = np.linalg.norm(off(q)[:3]), np.degrees(np.linalg.norm(off(q)[3:]) / 5)
            if mm > 4 or deg > 25:
                raise Refused(f"it can't do that move from here: it would be {mm:.0f} mm and {deg:.0f} deg off")
            rows.append(q)
            points.append(to)
        if min(self.kin.clearance(r)[0] for r in rows) < 3:
            raise Refused("the arm would hit itself")
        return np.array(rows), points

    def path(self, was, q):
        """The poses to go through from one place to another, the last one is q."""
        way = self.way(was, q)
        if why := self.in_the_way([was, *way]):
            raise Refused(f"{why} on the way there")
        return [*way]

    def sags(self, x, y):
        """How much lower than its servos say the free hand hangs there (mm): they hold, but the arm bends. The desk holds it up, so that only matters over something else."""
        return .04 * np.hypot(x, y)

    def reach(self, rows):
        """Through them in one go, and still at the last."""
        yield from self.go(rows)
        yield from self.settle(rows[-1])

    def sink(self, high, tilt=None):
        """Straight down to `high` mm over the desk, or as low as it can, or until something stops it. With the gripper tilted as it is, or `tilt` deg at the end, or as near
        to that as it gets: high up and far out it can't point straight down, but at the desk it can. Returns how high the fingertip is then."""
        q, (x, y, z) = self.at(), self.kin.fk(self.at())[0]
        end, rows, pitch = high + self.high(x, y), [], self.kin.pitch(q)
        for s in np.linspace(0, 1, max(2, round(abs(z - high - self.high(x, y)) / 10) + 1))[1:]:
            for more in (0, 2, 4, 6, 8) if s == 1 else (0,):  # near the arm's base the camera's board keeps it a few mm off the desk
                there, off = self.kin.ik((x, y, z + s * (end - z) + more), pitch if tilt is None else pitch + s * (90 - tilt - pitch), q)
                if off <= 2 and not self.hits(there):
                    break
            else:
                break
            q = there
            rows.append(q)
        if rows and (n := self.beside(q)) is not None:
            raise Refused(f"down there the hand would be right beside number {n}, and knock it over")
        *most, last = rows or [None]
        blocked = False
        if most:  # friction has it drift by some mm on the way: it corrects that before the fingers are down beside the thing
            blocked = yield from self.go(most, max(.4, abs(z - end) / DOWN * 1.5), BLOCKED, keep=True)
            if not blocked:
                yield from self.settle(most[-1])
        if rows and not blocked:
            blocked = yield from self.go(last, .3, BLOCKED, keep=True)
            if not blocked:
                yield from self.settle(last, 3)
        return self.tip()[2] - self.high(x, y)

    def feel(self, q):
        """Slowly and straight to q, until something stops it. Returns how far it still had to go then (mm)."""
        was, rows = self.at(), []
        a, b, now = self.kin.fk(was)[0].copy(), self.kin.fk(q)[0].copy(), was
        for s in np.linspace(0, 1, max(2, round(np.linalg.norm(b - a) / 10) + 1))[1:]:
            now, off = self.kin.ik(a + s * (b - a), (1 - s) * self.kin.pitch(was) + s * self.kin.pitch(q), np.r_[now[:4], was[4] + s * (q[4] - was[4])])
            if off > 2 or (why := self.hits(now)):
                raise Refused(f"it can't go straight there{off <= 2 and f': {why}' or ''}")
            rows.append(now)
        try:
            yield from self.go(rows, speed=SPEED / 4)
            yield from self.settle(q)  # friction alone leaves it some mm short
        except Bumped:
            pass
        if (left := np.linalg.norm(self.tip() - b)) < 5:  # friction alone can leave it that far off
            return 0
        self.extra = np.zeros(5)
        yield self.goals(read_arm(self.bus))  # stop pushing
        return left

    def stroke(self, rows, seconds, hard=False):
        """Through all of rows in one go, and just as they are. hard: against something that turns or gives way, but not easily."""
        yield from self.go(self.way(self.here(), rows[0]))
        yield from self.settle(rows[0])
        yield from self.go(rows, seconds * self.pace, keep=True, trim=3 if hard else 1, bump=STUCK_AT if hard else BUMP)

    def twist(self, deg):
        """Turns what it holds on the spot, or goes back round what it has just let go of. The wrist's axis goes past the middle between the fingers, so the
        whole arm moves along. Returns how far it got (deg)."""
        q, held = read_arm(self.bus), self.holding()  # where it really is: the jaws may have pulled it to one side
        wide = held.wide if held else self.wide or self.width()
        middle, pitch, was = self.kin.fk(q)[0] + (wide / 2 + FINGER) * self.turn()[:, 0], self.kin.pitch(q), q[4]
        clear = 0 if held else np.clip((self.width() - wide) / 2, 0, 8)  # the finger that stays still touches what it let go of, and would drag it back
        rows, rolls = [], np.linspace(was, was + deg, max(2, round(abs(deg) / 5) + 1))
        for roll, away in [*((roll, clear) for roll in rolls), (rolls[-1], min(clear, 1))]:
            q = np.r_[q[:4], roll]
            for _ in range(3):
                self.kin.fk(q)
                q, off = self.kin.ik(middle - (wide / 2 + FINGER + away) * self.turn()[:, 0], pitch, q)
            if off > 2 or not self.kin.lo[4] <= roll <= self.kin.hi[4] or self.hits(q):
                raise Refused(f"it can only turn from {self.kin.lo[4] - was:.0f} to {self.kin.hi[4] - was:.0f} deg from here, and less where it is out of reach or would hit itself")
            rows.append(q)
        if held and not self.grip.gentle:
            self.grip.again()
        try:
            yield from self.stroke(np.array(rows), abs(deg) / TWIST, hard=True)
        except Bumped:
            pass
        self.grip.full = LIGHT
        return read_arm(self.bus)[4] - was

    def tug(self, seconds):
        """Holds still until somebody pulls or pushes at it, or has taken what it holds, but at most that long. Returns whether they did."""
        yield from self.wait(.5)  # until it has stopped swinging
        for _, goals in zip(range(round(seconds * HZ)), compliant(self.bus, self.kin)):
            if goals or not self.holding():
                return True
            yield {}
        return False

    def undo(self):
        """After it ran into something: off that, the way it came, and what it holds goes back to where it took it. It would fall if the jaws just opened up there."""
        yield from self.go([*self.trail][::-1], speed=SPEED / 2)
        x, y, z = self.kin.fk(self.taken)[0]
        over = self.kin.ik((x, y, z + OVER), self.kin.pitch(self.taken), self.taken)[0]
        yield from self.go(self.path(self.here(), over))
        yield from self.feel(self.taken)
        yield from self.jaw(self.width() + 8)
        self.held = None
        yield from self.go(over)

    def loose(self):
        """Open they may be caught in something, and shut on something that doesn't move."""
        if self.grip.closed:
            yield from self.drop()
        else:
            yield from self.clamp()

    def drop(self):
        yield from self.jaw(self.width() + 8)
        self.held = None
        x, y, z = self.tip()
        up, off = self.kin.ik((x, y, max(z, OVER)), self.kin.pitch(self.at()), self.at())
        if off < 2:
            yield from self.go(up, OVER / DOWN)

    def touch(self, at, turn):
        """Returns the tip's place when it came to rest on the desk, as the encoders have it."""
        rows = self.line([(*at, OVER), (*at, 45), (*at, -15)], turn)
        yield from self.go(rows[0])
        yield from self.go(rows[1], .8)
        yield from self.settle(rows[1])
        n, behind = 3 * HZ, []
        for s in np.linspace(0, 1, n)[1:]:
            want = rows[1] + (rows[2] - rows[1]) * s
            yield self.goals(want)
            behind.append(self.tip()[2] - self.kin.fk(want)[0][2])
            if len(behind) > HZ and np.mean(behind[-5:]) > np.median(behind[HZ // 2:-10]) + 3:  # the arm needs a moment to get going
                break
        yield from self.wait(.2)
        return self.tip()

    def park(self, back=False):
        """back: first towards its base, and only then round. When it has run into something, only that way is sure to be free."""
        q, (x, y, z) = self.at(), self.tip()
        if np.abs(q - self.home).max() < 1:
            return
        if z < OVER - 20 and not self.up:  # somebody stopped it down there: straight up first
            up, off = self.kin.ik((x, y, OVER), self.kin.pitch(q), q)
            if off < 2:
                self.up = [up]
        past = [np.r_[q[0], self.home[1:]]] if back else []
        yield from self.go([*past, *self.way(past[0] if back else self.here(), self.home, must=True)])
