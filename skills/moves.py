"""Moves to set places. Nothing senses things in the way: each is only checked, before it starts, for hitting the table or
the arm itself, and is refused if it would."""
import copy

import numpy as np

from arm import ARM, MARGIN_DEG, SPEED, half_range, read_arm
from skills import HZ, Refused

EXTENDED = {"shoulder_lift": 0, "elbow_flex": -40}
RETRACTED = {"shoulder_lift": -75, "elbow_flex": 35}
DROP_MM = 76.2
FLOOR_MM, SELF_MM = 25, 5  # the arm's lowest point stays this far over the table, and its parts this far apart


def ends(bus):
    """How far each ARM joint may go either side of its zero without the servo ignoring it (deg)."""
    return np.array([half_range(bus, j) for j in ARM]) + MARGIN_DEG - 0.1


def profile(path):
    """Joint angles for each tick along path (rows of ARM angles), on a cosine profile at about SPEED."""
    path = np.array(path, float)
    deg = np.r_[0, np.abs(np.diff(path, axis=0)).max(axis=1).cumsum()]  # travelled so far by the joint moving most
    n = max(1, round(deg[-1] / SPEED * HZ))
    at = deg[-1] * (0.5 - 0.5 * np.cos(np.pi * np.arange(n + 1) / n))
    return np.column_stack([np.interp(at, deg, joint) for joint in path.T])


def check(kin, path):
    """Refuses a path with a pose too near the table or itself. One that starts too near may move away."""
    apart, low = np.array([kin.clearance(q) for q in path[::max(1, len(path) // 12)]] + [kin.clearance(path[-1])]).T
    if low.min() < min(FLOOR_MM, low[0] - 1):
        raise Refused(f"it would come {low.min():.0f} mm from the table")
    if apart.min() < min(SELF_MM, apart[0] - 1):
        raise Refused("the arm would hit itself")


def to(bus, kin, pose):
    """The joints in pose ({joint: deg}) there together; the others stay."""
    start = read_arm(bus, "Goal_Position")
    path = profile([start, np.clip([pose.get(j, q) for j, q in zip(ARM, start)], -ends(bus), ends(bus))])
    check(kin, path)
    for q in path:
        yield {j: q[ARM.index(j)] for j in pose}


def straight_down(bus, kin, mm):
    """Joint angles for each tick taking the tip mm straight down, or up if negative, at the angle it has."""
    q = np.clip(read_arm(bus, "Goal_Position"), -ends(bus), ends(bus))
    half = ends(bus) - MARGIN_DEG
    kin = copy.copy(kin)  # its limits are the caller's
    kin.lo, kin.hi = np.minimum(-half, q), np.maximum(half, q)
    tip, pitch, path = kin.fk(q)[0], kin.pitch(q), [q]
    for z in np.linspace(0, mm, 17)[1:]:
        q, err = kin.ik(tip - [0, 0, z], pitch, path[-1])
        if err > 1 or np.abs(q - path[-1]).max() > 15:  # out of reach, or the IK jumped to another way of getting there
            raise Refused("out of reach")
        path.append(q)
    path = profile(path)
    check(kin, path)
    return path


class Moves:
    """The moves that go back and forth, so need to remember where they are."""

    def __init__(self, bus, kin):
        self.bus, self.kin = bus, kin
        self.at = np.full(len(ARM), np.inf)  # the last goals these moves sent
        self.out = False  # whether extended
        self.drop, self.low = None, 0  # the way down, and how many ticks of it the arm is down

    def _catch_up(self):
        """If something else has moved the arm since: which pose it is nearer, and if it was down, up is from here."""
        now = read_arm(self.bus, "Goal_Position")
        if np.abs(now - self.at).max() > 1:
            low, self.at, self.low = self.low, now, 0
            self.out = now[1] > (EXTENDED["shoulder_lift"] + RETRACTED["shoulder_lift"]) / 2
            if low:
                self.drop = straight_down(self.bus, self.kin, -DROP_MM)[::-1]
                self.low = len(self.drop)

    def _send(self, goals):
        for j, deg in goals.items():
            self.at[ARM.index(j)] = deg
        return goals

    def _raise(self):
        while self.low:
            self.low -= 1
            yield self._send(dict(zip(ARM, self.drop[self.low])))

    def extend_retract(self):
        """To the other of EXTENDED and RETRACTED, back up first if lowered. Stopped on the way, the next one goes back."""
        self._catch_up()
        yield from self._raise()
        out = not self.out
        pose = EXTENDED if out else RETRACTED
        # the three joints' sum is the gripper's angle: the wrist makes up what the other two change
        for goals in to(self.bus, self.kin, pose | {"wrist_flex": self.at[1:4].sum() - sum(pose.values())}):
            self.out = out
            yield self._send(goals)

    def lower_raise(self):
        """DROP_MM straight down, or if it is down at all, back up."""
        self._catch_up()
        if self.low:
            yield from self._raise()
            return
        self.drop = straight_down(self.bus, self.kin, DROP_MM)
        for q in self.drop:
            self.low += 1
            yield self._send(dict(zip(ARM, q)))
