"""The arm holds still until you push or pull it, then goes where you take it, and holds there once you stop.

This is admittance control: measure the push, move the goal to suit. (Impedance control would set the motors' torque, but
these servos are driven by position.) Held at a goal, a servo is a spring: SERVO_NM for each degree it is bent. So:

  holding     the goals don't change. A joint bent TUG_DEG from where it rested is a push, and the whole arm gives way
  following   each tick the goals go to where your hand has the joints, plus what holds the arm's own weight there, so
              the springs stop pushing back. ASSIST_DEG helps along against the gearbox's friction, DAMP_S resists speed
  still       for STILL_S: holding again, there

The friction, about 0.5 to 1 deg of spring either way, is also why the arm doesn't sink when you let go: it covers an
error in the weight, or about 100 g in the gripper near the base and half that at full reach. With more, hold it still
before letting go.
"""
import numpy as np

from arm import ARM, P_GAIN, half_range, read_arm
from skills import HZ

SERVO_NM = 0.5 * P_GAIN / 160  # 0.5 at P 160, from the arm's error against its weight over a slow retract
TUG_DEG = 0.5  # less: starts at a lighter push
ASSIST_DEG = 0.4  # more: lighter to move. Near the friction's 1 it would keep going by itself
DAMP_S = 0  # more: thicker, like moving it through oil. The servos' own is about 0.03, and less than 0 takes from that
STILL_DPS, STILL_S = 3, 0.3


def compliant(bus, kin):
    half = np.array([half_range(bus, j) for j in ARM])
    q = read_arm(bus)
    lo, hi = np.minimum(-half, q), np.maximum(half, q)
    rest, speed, following, still = q.copy(), np.zeros(len(ARM)), False, 0
    while True:
        was, q = q, read_arm(bus)
        speed += ((q - was) * HZ - speed) / (0.04 * HZ)  # smoothed over 40 ms
        if not following:
            rest += (q - rest) / (2 * HZ)  # settling isn't a push
            following, still = np.abs(q - rest).max() > TUG_DEG, 0
        if not following:
            yield {}
            continue
        goal = q + kin.gravity(q) / SERVO_NM + ASSIST_DEG * np.tanh(speed / 10) - DAMP_S * speed
        still = still + 1 if np.abs(speed).max() < STILL_DPS else 0
        if still > STILL_S * HZ:
            rest, following = q.copy(), False
        yield dict(zip(ARM, np.clip(goal, lo, hi)))
