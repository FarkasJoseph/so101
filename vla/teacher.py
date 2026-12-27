"""Shows how the seconds of contact are done: chunk() says what the hand should do for the next moment, by where everything really is on bench.py's desk.

It has no plan and no memory. Whatever has happened, it goes on from how things are now, so it can be asked at any moment, also after something else has
driven the hand into a corner. What it says is what touch.py learns to say from pictures alone.

A step is what changes in one tick: mm across the jaws (towards the finger that moves), along the block or away from the arm, and up, deg of pitch and of the
wrist's roll, and what the jaws are told next (mm).
"""
import copy

import mujoco
import numpy as np

from bench import FAR, OPEN, SHUT, SHUTS, pitch, solve

TICK, CHUNK = .04, 15  # s, and how many ticks ahead
NEAR, WIDER, ROOM = 5, 13, 16  # mm between the block and the finger that stays as they come down, how much wider than it the jaws are open for that, and to let go of it
PRESS, HARD = .5, 1.2  # N that a block stands on the desk with when it is let go of. And that the fingertips press with as they close: the squeeze pushes them up
SOFT = .07  # N for each mm that the goal is too low: about how the arm gives
UP = 45  # mm: how high it lifts what it has taken
DROP = 4  # mm: from so high up it lets go of a block that it can only hold upright there. Of the real ones let go of 2.5 to 6.5 mm up, all 7 stood that leaned less than 4 deg
UPRIGHT, KEEPS = 1.8, 4  # deg: how straight it wants a block before it lets go of it, and if it can't get it any straighter than the second one it keeps it in the jaws:
# of 61 real dominoes 30 of 33 stood that leaned less than 4 as they were let go of, 8 of 14 from 4 to 6, and 2 of 12 beyond that

JUMPS = 40  # deg: no joint turns that far in one chunk
MOST = np.array([20, 20, 40, 40, 40, 40])  # deg, deg, and mm: as much of the truth is of use


def toward(e, most, gain=.3):
    """A part of the way there, and no more than that."""
    n = np.linalg.norm(e)
    return np.asarray(e) * min(gain, most / max(n, 1e-9))


class Scene:
    """All that matters, as it is now. step() is what comes of a step, about: that is how the teacher looks ahead."""

    def __init__(self, b, pending=np.zeros(5)):
        """pending: what the hand has been told to do, and hasn't done yet."""
        self.skill, self.size, self.along, self.heel = b.skill, b.size, b.along, b.heel
        tip, R, self.pitch, self.roll = b.tool()
        u = np.r_[R[:2, 0], 0] / np.hypot(*R[:2, 0])
        self.u, self.v, self.z = u, np.array([-u[1], u[0], 0]), np.array([0, 0, 1.])
        self.at, B = b.lies()
        up = np.sign(B[2, 0]) * B[:, 0]
        self.lean, self.sideways = [float(np.degrees(np.arcsin(np.clip(up @ w, -1, 1)))) for w in (self.v, u)]  # deg that what stands leans away from the arm, and across the jaws
        self.turn = float((np.degrees(np.arctan2(B[1, 1], B[0, 1]) - np.arctan2(u[1], u[0])) + 90) % 180 - 90)  # deg that the jaws still have to turn to close across it
        self.low, self.wide, self.jaw = b.lowest(), b.gap(), b.told[5]
        self.held, self.firm = len(b.touching()) == 2, abs(b.d.actuator_force[5]) / b.m.actuator_forcerange[5, 1]  # and how much of their full squeeze the jaws give
        self.tip, self.push = tip.copy(), b.presses()
        other, C = b.lies("other")
        told, down = b.told, np.array([0, 0, self.low])
        by_wrist = pitch(b.kin, solve(b.kin, b.kin.fk(told[:5])[0] - down, -40, told[4], told[:5])) - pitch(b.kin, told) + self.pitch + pending[3]
        self.least, self.spare = (by_wrist, tip[2] - self.low - self.heel - 1.5) if self.skill == "stand" else (0, 0)  # deg: the wrist can't bend up any further. mm: from the desk to the hand's heel if it is level
        self.room = float((other - self.at) @ self.v) - self.size[2] if abs(C[2, 0]) > .9 and abs((other - self.at) @ u) < self.size[1] else np.inf  # mm to the one that stands behind it
        self.step(np.r_[pending, self.jaw], moved=False)

    def step(self, s, moved=True):
        L, W, H = self.size
        go = s[0] * self.u + s[1] * self.v + s[2] * self.z
        if go[2] < 0:  # the desk stops it, and then it presses
            free = self.low if self.held and self.skill == "stand" else self.tip[2]
            self.push += max(0, -go[2] - max(free, 0)) * SOFT
            go[2] = max(go[2], -max(free, 0))
        elif self.push:
            lift = min(go[2], self.push / SOFT)
            self.push, go[2] = self.push - lift * SOFT, go[2] - lift
        self.tip += go
        self.pitch, self.roll = self.pitch + s[3], self.roll + s[4]
        if self.held:
            self.at, self.low = self.at + go, self.low + go[2]
            self.lean, self.sideways = self.lean + s[3], self.sideways - s[4]
        if self.skill == "grip" and not self.held:
            self.turn -= s[4]
            a = np.radians(s[4])
            self.u = np.cos(a) * self.u + np.sin(a) * self.v
            self.v = np.cross(self.z, self.u)
        if moved:
            self.jaw = s[5]
            goal = -5 if self.jaw <= SHUTS else self.jaw
            wide = np.clip(goal, self.wide - 6, self.wide + 4)
            off = self.at - self.tip
            between = abs(off @ self.v) < L / 2 and -W / 2 < off @ self.u < self.wide + W / 2 and (self.skill == "stand" or self.held or self.tip[2] < H * .7)
            if between and wide <= W:
                wide, self.held = W, True
            elif wide > W + 1:
                self.held = False
            self.wide, self.firm = wide, min(1, self.firm + .3) if self.held and self.jaw <= SHUTS else 0

    def truth(self):
        """How the block really is in the hand, or lies before it: deg that it leans away from the arm (flat on the desk: that the jaws still have to turn) and across the jaws,
        mm that its middle is across, along and up from the fingertip, and its lower end over the desk."""
        off, stands = self.at - self.tip, self.skill == "stand"
        return np.clip([self.lean if stands else self.turn, self.sideways * stands, off @ self.u, off @ self.v, off[2], self.low * stands], -MOST, MOST)


def grip(s):
    """From above a flat block: the fingers down on both sides of it, shut, and up."""
    L, W, H = s.size
    if s.jaw <= SHUTS:
        if s.held and (s.firm > .8 or s.tip[2] > H):
            return np.r_[0, 0, np.clip(.4 * (UP - s.tip[2]), 0, 4) if s.wide > W - 5 else 0, 0, 0, SHUT]
        if s.wide < W - 6:  # on nothing: open again
            return np.r_[0, 0, 2, 0, 0, W + WIDER]
    a = np.radians(s.turn)
    u = np.cos(a) * s.u + np.sin(a) * s.v
    want = s.at - (W / 2 + NEAR + OPEN) * u + s.along * np.cross(s.z, u)
    e = (want - s.tip)[:2]
    off = np.hypot(*e) + .3 * abs(s.turn)
    down, most = s.tip[2] < 2.5 or s.push > .7 * HARD and s.tip[2] < H, 6 if s.tip[2] < H else 3  # the other finger may be the lower one. Once they are down beside it, a mm more or less doesn't matter
    if down and off < 9 and (s.jaw < W + 5 or off < most and s.push > .7 * HARD):  # they are beside it, on the desk: shut
        return np.r_[0, 0, -.8 if s.push < HARD else 0, 0, 0, SHUT if s.jaw < W + 3 else s.jaw - 5]
    over = np.clip((off - most) / 2 + .5, 0, 1) * (H + 8)  # how high it has to stay until it is right over it
    slow = np.clip((s.tip[2] - H + 2) / 6, .2, 1) if off > 5 else 1  # down there it would shove the block away
    go = toward(e, 4 * slow)
    fall = np.clip(.35 * (over - s.tip[2]), -3.2, 3.2) if over > .5 or s.tip[2] > 4 else np.clip(-.35 * s.tip[2], -1.5, -.9) if s.push < HARD else 0
    return np.r_[go @ s.u[:2], go @ s.v[:2], fall, np.clip(.3 * (90 - s.pitch), -1.2, 1.2), np.clip(.3 * s.turn, -3, 3), W + WIDER]  # straight down, or one fingertip would be lower than the other


def stand(s):
    """With a block in the jaws over the desk: upright, down until it presses, let go of it to both sides, and away."""
    L, W, H = s.size
    beside = (s.at - s.tip) @ s.u - W / 2 - OPEN  # mm between it and the finger that stays
    if s.jaw <= SHUTS and s.held:
        bend = max(-s.lean, s.least - s.pitch, -(s.spare + DROP) / 1.8 - s.pitch)
        up = np.clip(-1.8 * (s.pitch + bend) - s.spare, 0, DROP)  # mm: the heel is 1.8 lower with each deg that the hand points up
        off, keeps = max(abs(bend), abs(s.sideways)), abs(s.lean + bend) > KEEPS
        over = 4 if keeps or off > 2 and s.low > 3 else up
        if off < UPRIGHT and not keeps and (s.low < .3 and s.push > .6 * PRESS or up > .3 and s.low < up + .5):
            return np.r_[0, 0, 0, 0, 0, W + 2]
        down = np.clip(.3 * (over - s.low), -2.6 if s.low > 12 else -1.2, 1) if over or s.low > 3 else -.8 if s.low > .3 else -1.4 if s.push < .6 * PRESS else 0
        return np.r_[0, max(-2, s.room - 8) if s.room < 7 else 0, down, np.clip(.3 * bend, -1.8, 1.8), np.clip(.3 * s.sideways, -1.8, 1.8), SHUT]
    if s.held:  # still touching it
        return np.r_[0, 0, 0, 0, 0, min(max(s.jaw, W) + 4, W + ROOM)]
    away = (s.at - s.tip) @ s.v  # mm that it is ahead of the fingertip
    if away < 15 and beside < 4:
        return np.r_[-np.clip(.5 * (5.5 - beside), 0, 1.6), 0, 0, 0, 0, min(max(s.jaw, W) + 4, W + ROOM)]
    if away < 15 and s.jaw < W + ROOM - 1:
        return np.r_[0, 0, 0, 0, 0, s.jaw + 4]
    back = np.clip(.35 * (FAR + 5 - np.hypot(*(s.at - s.tip)[:2])), 0, 5)
    return np.r_[0, -back, .15 * back, 0, 0, W + ROOM]


def chunk(scene):
    """What to do for the next CHUNK ticks: rows of how far the goal has moved from where it is now, across, along, up (mm), pitch and roll (deg), and what the jaws are told (mm)."""
    s, out, u, v = copy.deepcopy(scene), np.zeros((CHUNK, 6)), scene.u, scene.v
    far, bent = np.zeros(3), np.zeros(2)
    for k in range(CHUNK):
        a = (grip if s.skill == "grip" else stand)(s)
        far += a[0] * s.u + a[1] * s.v + a[2] * s.z
        bent += a[3:5]
        s.step(a)
        out[k] = far @ u, far @ v, far[2], *bent, a[5]
    return out


def goal(kin, row, told):
    """The joints' next goals for such a row, that goes out from where `told` has the hand."""
    tip = kin.fk(told[:5])[0].copy()
    x = kin.d.xmat[kin.gripper].reshape(3, 3)[:2, 0]
    u = x / np.hypot(*x)
    q, was = solve(kin, tip + [row[0] * u[0] - row[1] * u[1], row[0] * u[1] + row[1] * u[0], row[2]], pitch(kin, told) + row[3], told[4] + row[4], told[:5]), told[:5]
    if np.abs(q - was)[:4].max() > JUMPS:  # it can't get there, or only with the arm the other way round
        q = was
    return np.r_[np.clip(q, kin.lo, kin.hi), row[5]]
