"""Measure the few degrees between LeRobot's joint zeros and the kinematic model's, and the table's height, from touches
on the corners of a sheet of paper. Saves them to calibration/<id>.json, which kinematics.py (and so goto.py) reads.

    uv run calibrate.py                     # a letter sheet, landscape
    uv run calibrate.py --sheet 297x210     # A4: the side facing the arm first, in mm

Torque stays off: you move the arm by hand. Tape the sheet flat in front of the arm, centred, a long edge facing it,
that edge about 10 cm out from the shoulder's turning axis (the middle of the part that turns on top of the base). Shut
the gripper. Then touch each corner twice with the middle of the fixed jaw's end face (the jaw that doesn't move when
the gripper opens): once pointing as near straight down as the arm goes, once tilted about 45 deg toward horizontal.

The fit solves for shoulder_lift's, elbow_flex's and wrist_flex's offsets, plus where the sheet lies and the table's
height. shoulder_pan's offset would turn every touch about the base just as turning the sheet does, so the fit can't
tell them apart: it stays 0, and the work frame's x axis is wherever shoulder_pan reads 0. wrist_roll's barely moves the
tip (0.2 mm a degree), so it stays 0 too.
"""
import argparse
import datetime
import json
import time

import numpy as np
from scipy.optimize import least_squares

from arm import ARM, open_arm
from kinematics import Kinematics, calibration_path

CORNERS = ["near left", "near right", "far right", "far left"]  # left as the arm sees it: stand behind it to judge
TILTS = {"steep": "pointing as near straight down as it goes", "shallow": "tilted about 45 deg toward horizontal"}
STILL_DEG = 0.5  # a touch is read again if any joint moved more than this while it was read
GOOD_MM = 1.5  # rms of the touches' misfit under this is a good calibration


def read_still(bus):
    """The arm joints' mean reading over 0.2 s, or None if the arm moved meanwhile."""
    reads = []
    for _ in range(10):
        r = bus.sync_read("Present_Position", ARM)
        reads.append([r[j] for j in ARM])
        time.sleep(0.02)
    reads = np.array(reads)
    return None if np.ptp(reads, axis=0).max() > STILL_DEG else reads.mean(axis=0)


def sheet_corners(width, depth):
    """The corners in CORNERS order, in the sheet's frame: origin at its centre, x away from the arm, y left (mm)."""
    return np.array([[-depth / 2, width / 2], [-depth / 2, -width / 2], [depth / 2, -width / 2], [depth / 2, width / 2]])


def fit(touches, corners):
    """touches: (corner index, LeRobot joint angles) pairs. Unknowns, x: lift, elbow and wrist_flex offsets (deg), the
    sheet centre's x and y (mm), its turn about z (deg), the table's height (mm). Returns x, its 1-sigma uncertainty, and
    each touch's misfit (mm)."""
    kin = Kinematics()

    def residual(x):
        kin.offsets = np.r_[0, x[:3], 0]
        c, s = np.cos(np.radians(x[5])), np.sin(np.radians(x[5]))
        want = [[x[3] + c * cx - s * cy, x[4] + s * cx + c * cy, x[6]] for cx, cy in corners[[i for i, _ in touches]]]
        return np.concatenate([kin.fk(q)[0] for _, q in touches]) - np.ravel(want)

    tips = np.array([kin.fk(q)[0] for _, q in touches])
    sol = least_squares(residual, np.r_[0, 0, 0, tips[:, 0].mean(), tips[:, 1].mean(), 0, tips[:, 2].mean()])
    dof = len(sol.fun) - len(sol.x)
    sigma = np.sqrt(np.diag(np.linalg.inv(sol.jac.T @ sol.jac)) * (sol.fun @ sol.fun) / dof)
    return sol.x, sigma, np.linalg.norm(sol.fun.reshape(-1, 3), axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="the servo board's serial port (default: the only one plugged in)")
    ap.add_argument("--id", default="makecu", help="lerobot-calibrate's --robot.id for this arm (default makecu)")
    ap.add_argument("--sheet", default="279.4x215.9", help="the sheet's width (the side facing the arm) x depth, mm "
                                                           "(default: letter, landscape)")
    args = ap.parse_args()
    width, depth = map(float, args.sheet.lower().split("x"))
    corners = sheet_corners(width, depth)

    bus = open_arm(args.port, args.id)
    touches = []
    try:
        print("Torque is off. Touch each corner with the middle of the fixed jaw's end face, gripper shut, and hold\n"
              "the arm still while you press Enter.")
        for i, corner in enumerate(CORNERS):
            for how in TILTS.values():
                input(f"  {corner} corner, {how}: ")
                while (q := read_still(bus)) is None:
                    input("  The arm moved while it was read: hold it still and press Enter again. ")
                touches.append((i, q))
    finally:
        bus.disconnect(disable_torque=True)

    x, sigma, misfit = fit(touches, corners)
    print("\nMisfit of each touch (mm):")
    for (i, _), tilt, e in zip(touches, list(TILTS) * len(CORNERS), misfit):
        print(f"  {CORNERS[i]:10s} {tilt:7s} {e:5.1f}")
    rms = np.sqrt(np.mean(misfit ** 2))
    offsets = dict(zip(ARM, [0.0, *np.round(x[:3], 2), 0.0]))
    print("\nOffsets, deg (model angle = LeRobot angle + offset):")
    for j, s in zip(ARM[1:4], sigma[:3]):
        print(f"  {j:14s} {offsets[j]:+6.2f} +- {s:.2f}")
    print(f"Table {x[6]:+.1f} mm from the base's underside. Sheet centre at ({x[3]:.0f}, {x[4]:+.0f}) mm, turned "
          f"{x[5]:+.1f} deg from the arm's x axis.")
    print(f"RMS misfit {rms:.1f} mm: " + ("good." if rms <= GOOD_MM else
          f"over {GOOD_MM}. If one touch stands out above, it was probably off its corner; run again."))
    if rms > 3 * GOOD_MM:
        print("That large usually means the corners went in a different order, or the sheet isn't letter size: "
              "check --sheet.")

    path = calibration_path(args.id)
    if input(f"\nSave to {path}? Type yes: ").strip() != "yes":
        print("Not saved.")
        return
    c, s = np.cos(np.radians(x[5])), np.sin(np.radians(x[5]))
    sheet = {name: [round(x[3] + c * cx - s * cy, 1), round(x[4] + s * cx + c * cy, 1), 0.0]
             for name, (cx, cy) in zip(CORNERS, corners)}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "date": datetime.date.today().isoformat(),
        "offsets_deg": offsets,
        "table_z_mm": round(x[6], 2),
        "rms_mm": round(rms, 2),
        "sheet_corners_mm": sheet,  # in the work frame, for checking with goto.py
        "touches": [{"corner": CORNERS[i], "q_deg": dict(zip(ARM, np.round(q, 3)))} for i, q in touches],
    }, indent=2))
    print("Saved. To check it, run goto.py and send the tip 10 mm over each corner:")
    for name, (cx, cy, _) in sheet.items():
        print(f"  {name:10s} {cx:.0f} {cy:.0f} 10")


if __name__ == "__main__":
    main()
