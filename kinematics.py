"""Where the gripper's tip is for given joint angles, and the joint angles that put it somewhere, on TheRobotStudio's
MuJoCo model of the SO-101 (model/so101_new_calib.xml, used for its geometry only: no physics).

Angles in and out are LeRobot's degrees, whose zero is the middle of each joint's calibrated range. The model's zero is
nearly the same pose, and calibrate.py measures the few degrees between them: model angle = LeRobot angle + offset.

Positions are mm in the work frame: origin on the table under the shoulder_pan axis, x forward (where shoulder_pan reads
0), y to the arm's left, z up from the table. The tip is the middle of the fixed jaw's end face, the point that touches
things when the gripper is shut.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent
MODEL = ROOT / "model" / "so101_new_calib.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CHAIN = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]  # bodies, in order
TIP = np.array([-10.2, -0.2, -104.2]) / 1000  # in the gripper body's frame, from the jaw's mesh; -z points out of it
PITCH_WEIGHT = 0.01  # IK trades 1 deg of pitch for 0.01 mm of position: position comes first


def calibration_path(arm_id):
    return ROOT / "calibration" / f"{arm_id}.json"


def turned_about(pos, quat, axis, at):
    """For the model: the gripper's place (pos and quat, in its parent) and its joint's (pos and axis), when the wrist turns
    about another line, and with it at `at` deg the gripper is where it was. axis: see Kinematics."""
    beside, along = np.r_[axis[:2], 0] / 1000, np.r_[np.radians(axis[2:]), 1]
    along /= np.linalg.norm(along)
    there = Rotation.from_quat(quat, scalar_first=True) * Rotation.from_euler("z", at, degrees=True)
    zero = there * Rotation.from_rotvec(-np.radians(at) * along)
    return pos + there.apply(beside) - zero.apply(beside), zero.as_quat(scalar_first=True), beside, along


class Kinematics:
    def __init__(self, offsets=(0, 0, 0, 0, 0), table_z=0.0, axis=(0, 0, 0, 0)):
        """offsets: degrees per ARM joint, from calibrate.py. table_z: the table's height in the model's base frame,
        mm (0 for an arm standing on the table). axis: the line that the wrist really turns about: how far it runs beside
        the model's (mm, x and y in the gripper's frame) and is tilted against it (deg). At -90 deg, where this arm was
        measured, that changes nothing."""
        self.offsets, self.axis = np.asarray(offsets, float), axis
        self.m = self.drawing().compile()
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(j).qposadr[0] for j in ARM]
        self.gripper = self.m.body("gripper").id
        self.dof = [self.m.joint(j).dofadr[0] for j in ARM]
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
        return cls([cal["offsets_deg"][j] for j in ARM], cal["table_z_mm"], cal.get("wrist_axis", (0, 0, 0, 0)))

    def drawing(self):
        """The model with this arm's own wrist, for whoever wants to add something to it."""
        spec = mujoco.MjSpec.from_file(str(MODEL))
        hand, roll = spec.body("gripper"), spec.joint("wrist_roll")
        hand.pos, hand.quat, roll.pos, roll.axis = turned_about(hand.pos, hand.quat, self.axis, self.offsets[4] - 90)
        return spec

    def fk(self, q):
        """Tip position (mm, work frame) and the unit vector it points along, for LeRobot joint angles q (deg)."""
        self.d.qpos[self.qadr] = np.radians(np.asarray(q, float)[:5] + self.offsets)
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.gripper].reshape(3, 3)
        return (self.d.xpos[self.gripper] + R @ TIP) * 1000 - self.origin, -R[:, 2]

    def gravity(self, q):
        """The torque each joint needs to hold the arm's own weight at q (N.m)."""
        self.d.qpos[self.qadr] = np.radians(np.asarray(q, float)[:5] + self.offsets)
        mujoco.mj_forward(self.m, self.d)
        return self.d.qfrc_bias[self.dof].copy()

    def clearance(self, q):
        """At q, how far apart the arm's parts are at the nearest, leaving out neighbours and the wrist against the jaw, and
        how far over the table its lowest moving point is (mm). By the parts' convex hulls, without anything in the gripper."""
        self.fk(q)
        m, d = self.m, self.d
        geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        body = {g: m.body(m.geom_bodyid[g]).name for g in geoms}
        apart = min(mujoco.mj_geomDistance(m, d, a, b, 0.1, None) for a in geoms for b in geoms
                    if CHAIN.index(body[b]) - CHAIN.index(body[a]) > 1 and body[a] != "wrist")
        low = 1.0
        for g in geoms:
            if CHAIN.index(body[g]) > 1:
                v = m.mesh_vertadr[m.geom_dataid[g]]
                verts = m.mesh_vert[v:v + m.mesh_vertnum[m.geom_dataid[g]]]
                low = min(low, d.geom_xpos[g][2] + (verts @ d.geom_xmat[g].reshape(3, 3)[2]).min())
        return apart * 1000, low * 1000 - self.origin[2]

    def pitch(self, q):
        """How far the tip points below horizontal (deg): 90 is straight down."""
        return np.degrees(np.arcsin(np.clip(-self.fk(q)[1][2], -1, 1)))

    def ik(self, pos, pitch, q0):
        """LeRobot joint angles (deg) putting the tip at pos (mm), pointing `pitch` deg below horizontal as nearly as
        that position allows. wrist_roll stays at q0's. Tries from q0 and from the zero pose, and keeps whichever ends
        nearer pos. Returns (q, how far the tip ends from pos in mm)."""
        pos, q0 = np.asarray(pos, float), np.asarray(q0, float)[:5]
        q, lo, hi = q0.copy(), self.lo[:4], self.hi[:4]

        def off(x):  # mm, and deg of pitch: over 90 deg when it points back at the base, or there would be a kink at straight down
            q[:4] = x
            p, a = self.fk(q)
            out = math.copysign(math.hypot(a[0], a[1]), a[0] * p[0] + a[1] * p[1])
            return np.array([p[0] - pos[0], p[1] - pos[1], p[2] - pos[2], PITCH_WEIGHT * (math.degrees(math.atan2(-a[2], out)) - pitch)])

        def nearest(x):  # Levenberg-Marquardt within the joints' limits. scipy's least_squares ends at the same place, but the arm stood still for a second and more meanwhile
            x, damp = np.clip(x, lo, hi), 1e-3
            r = off(x)
            for _ in range(60):
                slopes = np.array([off(x + d) - r for d in 1e-4 * np.eye(4)]).T / 1e-4
                pull, bent = slopes.T @ r, slopes.T @ slopes
                stuck = (x <= lo) & (pull > 0) | (x >= hi) & (pull < 0)  # a joint that is at its limit and would go further stays there, and the others make up for it
                pull[stuck], bent[stuck], bent[:, stuck] = 0, 0, 0
                while damp < 1e8:
                    to = np.clip(x - np.clip(np.linalg.solve(bent + np.diag(damp * np.diag(bent) + 1e-6 + stuck), pull), -20, 20), lo, hi)
                    now = off(to)
                    if now @ now < r @ r:
                        break
                    damp *= 5
                else:
                    break
                moved, gain = np.abs(to - x).max(), r @ r - now @ now
                x, r, damp = to, now, max(damp / 10, 1e-9)
                if moved < 1e-4 or gain < 1e-6 * (r @ r):
                    break
            return x, r

        best = None
        for seed in (q0[:4], np.zeros(4)):
            x, r = nearest(seed)
            err = np.linalg.norm(r[:3])
            if best is None or err < best[1] - 0.1:
                best = (np.r_[x, q0[4]], err)
            if err < 0.1:  # the other one would have to be 0.1 mm nearer
                break
        return best
