"""Send the gripper's tip to points you type, in mm in the work frame: origin on the table under the shoulder's turning
axis, x forward, y to the arm's left, z up from the table (see kinematics.py). Uses calibrate.py's offsets for --id.

    uv run goto.py
    x y z [pitch]: 200 0 50         200 mm out, 50 mm over the table, pointing straight down if it can
    x y z [pitch]: 250 -60 20 45    pointing 45 deg below horizontal
    x y z [pitch]:                  Enter alone: back to where it started, then torque off

A tip near the table first rises HOP_MM, and every move comes down onto its point from HOP_MM above it, so the jaw never
drags along the table. Each move is solved before anything moves, and refused if it is out of reach. After each, the
joint readings give where the tip ended up. Nothing checks for collisions: the IK only keeps each joint inside its
calibrated range.
"""
import argparse

import numpy as np

from arm import ARM, half_range, move, open_arm, read_arm, torque_on
from kinematics import Kinematics

HOP_MM = 30
REACH_MM = 1.0  # a point the IK can't get the tip within this of is out of reach


def plan(kin, waypoints, pitch, q):
    """Joint angles for each waypoint in turn, or None and why not."""
    qs = []
    for w in waypoints:
        aim = -np.degrees(np.arctan2(w[1], w[0]))  # face the point first, or a turn over 150 deg can end bent over backwards
        q, err = kin.ik(w, pitch, np.r_[aim, q[1:]])
        if err > REACH_MM:
            return None, f"({w[0]:.0f}, {w[1]:.0f}, {w[2]:.0f}) is out of reach: the nearest the tip gets is {err:.0f} mm off"
        qs.append(q)
    return qs, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="the servo board's serial port (default: the only one plugged in)")
    ap.add_argument("--id", default="makecu", help="lerobot-calibrate's --robot.id for this arm (default makecu)")
    args = ap.parse_args()
    kin = Kinematics.load(args.id)

    bus = open_arm(args.port, args.id)
    half = np.array([half_range(bus, j) for j in ARM])
    kin.lo, kin.hi = np.maximum(kin.lo, -half), np.minimum(kin.hi, half)  # the IK keeps inside the calibrated ranges
    try:
        tip = kin.fk(read_arm(bus))[0]
        print(f"The tip is at ({tip[0]:.0f}, {tip[1]:.0f}, {tip[2]:.0f}) mm. Torque goes on next and the arm holds "
              f"where it is: put it in its rest pose first.")
        if input("Is the space around the arm clear? Type yes to go: ").strip() != "yes":
            return
        rest = torque_on(bus)
        while line := input("x y z [pitch]: ").replace(",", " ").split():
            try:
                pos, pitch = np.array(line[:3], float), float(line[3]) if len(line) > 3 else 90.0
            except ValueError:
                print("  Type three or four numbers, e.g. 200 0 50")
                continue
            q = read_arm(bus)
            tip = kin.fk(q)[0]
            waypoints = [tip + [0, 0, HOP_MM]] if tip[2] < HOP_MM else []
            qs, why = plan(kin, waypoints + [pos + [0, 0, HOP_MM], pos], pitch, q)
            if why:
                print(f"  Not moved: {why}")
                continue
            for q in qs:
                move(bus, dict(zip(ARM, q)))
            q = read_arm(bus)
            tip = kin.fk(q)[0]
            print(f"  tip at ({tip[0]:.1f}, {tip[1]:.1f}, {tip[2]:.1f}), {np.linalg.norm(tip - pos):.1f} mm from the "
                  f"point, pointing {kin.pitch(q):.0f} deg down")
        q = read_arm(bus)
        tip = kin.fk(q)[0]
        if tip[2] < HOP_MM and (qs := plan(kin, [tip + [0, 0, HOP_MM]], kin.pitch(q), q)[0]):
            move(bus, dict(zip(ARM, qs[0])))
        move(bus, rest)
        bus.disable_torque()
        print("Back where it started; torque off.")
    except BaseException as e:
        print(f"\nStopped: {type(e).__name__} {e}. The arm is holding its last target.")
        input("Support the arm, then press Enter: torque goes off and it goes limp. ")
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
