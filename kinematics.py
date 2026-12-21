"""Where the gripper's tip is for given joint angles, and the joint angles that put it somewhere, on TheRobotStudio's
MuJoCo model of the SO-101 (model/so101_new_calib.xml, used for its geometry only: no physics).

Angles in and out are LeRobot's degrees, whose zero is the middle of each joint's calibrated range. The model's zero is
nearly the same pose, and calibrate.py measures the few degrees between them: model angle = LeRobot angle + offset.

Positions are mm in the work frame: origin on the table under the shoulder_pan axis, x forward (where shoulder_pan reads
0), y to the arm's left, z up from the table. The tip is the middle of the fixed jaw's end face, the point that touches
things when the gripper is shut.
"""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).parent
MODEL = ROOT / "model" / "so101_new_calib.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TIP = np.array([-10.2, -0.2, -104.2]) / 1000  # in the gripper body's frame, from the jaw's mesh; -z points out of it
PITCH_WEIGHT = 0.01  # IK trades 1 deg of pitch for 0.01 mm of position: position comes first


def calibration_path(arm_id):
    return ROOT / "calibration" / f"{arm_id}.json"


class Kinematics:
    def __init__(self, offsets=(0, 0, 0, 0, 0), table_z=0.0):
        """offsets: degrees per ARM joint, from calibrate.py. table_z: the table's height in the model's base frame,
        mm (0 for an arm standing on the table)."""
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(j).qposadr[0] for j in ARM]
        self.gripper = self.m.body("gripper").id
        self.offsets = np.asarray(offsets, float)
        # the model's limits, in LeRobot's degrees
        self.lo, self.hi = np.degrees(self.m.jnt_range[[self.m.joint(j).id for j in ARM]].T) - self.offsets
        mujoco.mj_kinematics(self.m, self.d)
        pan_axis = self.d.xpos[self.m.body("shoulder").id] * 1000
        self.origin = np.array([pan_axis[0], pan_axis[1], table_z])

    @classmethod
    def load(cls, arm_id):
        """With calibrate.py's offsets for this arm, or none (and a warning) before it has run."""
        path = calibration_path(arm_id)
        if not path.exists():
            print(f"No {path}: using zero offsets, so positions may be off by a centimetre or two. Run calibrate.py.")
            return cls()
        cal = json.loads(path.read_text())
        return cls([cal["offsets_deg"][j] for j in ARM], cal["table_z_mm"])

    def fk(self, q):
        """Tip position (mm, work frame) and the unit vector it points along, for LeRobot joint angles q (deg)."""
        self.d.qpos[self.qadr] = np.radians(np.asarray(q, float)[:5] + self.offsets)
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.gripper].reshape(3, 3)
        return (self.d.xpos[self.gripper] + R @ TIP) * 1000 - self.origin, -R[:, 2]

    def pitch(self, q):
        """How far the tip points below horizontal (deg): 90 is straight down."""
        return np.degrees(np.arcsin(np.clip(-self.fk(q)[1][2], -1, 1)))

    def ik(self, pos, pitch, q0):
        """LeRobot joint angles (deg) putting the tip at pos (mm), pointing `pitch` deg below horizontal as nearly as
        that position allows. wrist_roll stays at q0's. Tries from q0 and from the zero pose, and keeps whichever ends
        nearer pos. Returns (q, how far the tip ends from pos in mm)."""
        pos, q0 = np.asarray(pos, float), np.asarray(q0, float)[:5]

        def residual(x):
            p, a = self.fk(np.r_[x, q0[4]])
            return np.r_[p - pos, PITCH_WEIGHT * (np.degrees(np.arcsin(np.clip(-a[2], -1, 1))) - pitch)]

        best = None
        for seed in (q0[:4], np.zeros(4)):
            x = least_squares(residual, np.clip(seed, self.lo[:4], self.hi[:4]), bounds=(self.lo[:4], self.hi[:4])).x
            q = np.r_[x, q0[4]]
            err = np.linalg.norm(self.fk(q)[0] - pos)
            if best is None or err < best[1] - 0.1:
                best = (q, err)
        return best
