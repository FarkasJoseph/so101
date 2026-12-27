"""A piece of the simulated desk to practise the seconds of contact on: "grip" takes hold of a flat block, "stand" sets one down on its end and lets go of it.
No two tries are alike. What touches what and how, how the servos lag, how far the hand is from where it believes it is, the block, the light and where both
cameras sit: each try draws all of that anew, from the ranges in TOUCH and LOOKS.

teacher.py shows how it is done, touch.py learns it. Places are mm in the arm's work frame, as in kinematics.py. How the hand is turned is its pitch (deg: 90 points
straight down, 0 is level) and the wrist's roll. Pictures come from the wrist's camera and from the one at the side, cut out around the fingertips.
"""
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "agent"), str(HERE.parent / "labs")]
import table  # noqa: E402
from arm import ARM, MOTORS  # noqa: E402
from hands import Hands  # noqa: E402
from kinematics import TIP  # noqa: E402
from sim_arm import STEP, SimBus  # noqa: E402

# How things touch and how the arm gives way: around what was measured on the real arm for the branch sim-fidelity-from-real-runs. When that finds out more it belongs in here, and
# then the policy has to learn again
TOUCH = dict(
    desk=(.15, .6),  # friction of a block on the desk
    taped=(.6, 1.6),  # and at the fingertip that stays still, which has a rubbery coat
    smooth=(.25, .6),  # and at the one that moves
    turns=(.0005, .0015),  # m: how much a fingertip keeps a block from turning in it, for each N
    dense=(.9, 1.5),  # g/cm3
    gives=(.22, .42),  # N.m for each deg that the arm's plastic gives way behind each motor, where its encoder doesn't see it. Pressed on the desk the hand is 1 cm from where its joints say
    spring=(.37, .5),  # N.m for each deg that a motor is behind its goal
    sticks=(.12, .28),  # N.m that the gears take
    loaded=(.1, .3),  # and more for each N.m that goes through them
    spins=(.008, .016),  # N.m that turning takes, for each deg/s
    squeeze=(.3, .45),  # N.m for each deg that the jaws' motor is behind
    most=(1.5, 2.4),  # N.m that it gives at most
    bends=(1, 3.5),  # mm that the fingers give for each of these N.m. The jaws' motor doesn't see that: it reads what it holds as that much narrower
    play=(0, .4))  # deg between the gears' teeth, each way
ROUND = 1.5  # mm: how round a block's edges are. It is three boxes, each of them full size along one side only
SMALLER = ROUND * (1 - np.eye(3))
PADS = {"gripper": ([-.0129, -.0037, -.096], [.004, .005, .008]), "moving_jaw_so101_v1": ([-.0114, -.0745, .0225], [.004, .008, .005])}  # the fingertips: where, and half their size (m)
HEEL = 30, 36  # mm: how low the level hand gets, by its tip, before it rests on the desk itself
SHUT, SHUTS = -20, -10  # mm: what the jaws are told to squeeze, and any goal below the second one means that too
OPEN = 1.5  # mm from the tip, the middle of the fixed finger's end, to the side that touches things

# How far off the hand is from where it believes it is: mm across the jaws, along the block and up, deg of pitch (the real one points 2.3 lower) and roll. And the cameras, mm and deg
LOOKS = dict(hand=(3, 3, (-1, 5), 2.5, 1.5), wrist=(3, 1.2), side=(8, 1.5), late=(.04, .12))
SIDE = [386.9, 390.7, 140.7, -.7537, -2.1157, 1.6499, 6.9478]  # the camera at the side: where (mm), its rotation vector (right, down, ahead) and the log of its focal length (pixels)
SIZE = 320, 180  # of the policy's pictures
CUT = 200, 160, 2.5  # the part of the wrist's picture that it gets: from where, and how many pixels make one
AROUND = 1.5, -14  # the side's: how many pixels make one, and how far over the fingertip its middle is (mm)
HOLD = 41.5  # mm: how far over the lower end of a block the level hand holds it. Any lower, and it rests on the desk itself
FAR = 60  # mm: how far the hand goes away from what it has let go of


def coarse(file, cell):
    """An STL file with one corner for each `cell` m of it: the arm's own files are so fine that a picture takes 40 ms, not 3."""
    raw = np.fromfile(file, np.uint8)[84:].reshape(-1, 50)[:, 12:48].copy().view(np.float32).reshape(-1, 3)
    _, spot = np.unique(np.round(raw / cell).astype(np.int64) @ [1, 1 << 20, 1 << 40], return_inverse=True)
    corners = np.array([np.bincount(spot, raw[:, k]) for k in range(3)]).T / np.bincount(spot)[:, None]
    faces = spot.reshape(-1, 3)
    faces = faces[(faces != np.roll(faces, 1, 1)).all(1)]
    return corners.astype(np.float32), faces[np.unique(np.sort(faces, 1), axis=0, return_index=True)[1]]


def rounded(size, corner, edge):
    """The corners of a block (m) whose four long edges are that round, and all the others `edge`."""
    half, out = np.array(size) / 2, []
    for a in np.radians(np.arange(0, 360, 15)):
        for up in np.radians([0, 45, 90]):
            c, s, r = np.cos(a), np.sin(a), corner - edge * (1 - np.cos(up))
            for z in (-1, 1):
                out.append([np.copysign(half[0] - corner, c) + r * c, np.copysign(half[1] - corner, s) + r * s, z * (half[2] - edge * (1 - np.sin(up)))])
    return np.array(out, np.float32)


def wood(rng, n=768):
    """A picture of a varnished desk: fine dark streaks along the grain, and broad bands."""
    noise = lambda w, h: cv2.resize(rng.random((max(2, n // h), max(2, n // w))).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) - .5
    streaks = noise(rng.integers(30, 90), 1) + .7 * noise(rng.integers(60, 200), 3) + .5 * noise(400, rng.integers(20, 80))
    tone = np.array([rng.uniform(.3, .65)]) * [1, rng.uniform(.52, .75), rng.uniform(.3, .6)]
    if rng.random() < .15:
        tone = rng.uniform(.15, .9, 3)
    im = np.clip(tone * (1 + rng.uniform(.15, .6) * streaks[..., None]), 0, 1)
    return np.uint8(255 * (im if rng.random() < .5 else im.transpose(1, 0, 2)))


def room(rng, n=256):
    """What may be behind the desk: blobs, bars and squares in any colour."""
    im = np.full((n, n, 3), rng.integers(0, 255, 3) * (1 if rng.random() < .6 else .15), np.uint8)
    if rng.random() < .4:
        for k in range(0, n, step := int(rng.integers(8, 40))):  # a checked blanket
            im[k:k + step // 3], im[:, k:k + step // 3] = rng.integers(0, 255, 3), rng.integers(0, 255, 3)
    for _ in range(rng.integers(4, 25)):
        (x, y), (w, h), c = rng.integers(0, n, 2), rng.integers(5, n // 2, 2), rng.integers(0, 255, 3).tolist()
        cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), c, -1) if rng.random() < .6 else cv2.circle(im, (int(x), int(y)), int(w // 2), c, -1)
    return np.uint8(cv2.GaussianBlur(im, (0, 0), rng.uniform(.5, 3)) * (1 if rng.random() < .6 else rng.uniform(.05, .4)))


def pitch(kin, q):
    """How far below level the hand points, by what the arm believes: over 90 it points back at its base."""
    return float(np.sum(q[1:4]) + kin.offsets[1:4].sum())


def solve(kin, tip, bend, roll, q):
    """The joint angles that put the tip there with that pitch and roll, starting from q which is near that: kin.ik(), but ten times as quick. The pitch only as far as the wrist
    can bend."""
    q, jac = np.r_[q[:4], roll], np.zeros((3, kin.m.nv))
    for _ in range(12):
        off, left = np.asarray(tip) - kin.fk(q)[0], bend - pitch(kin, q)
        if np.abs(off).max() < .02 and abs(left) < .01:
            break
        mujoco.mj_comPos(kin.m, kin.d)
        mujoco.mj_jac(kin.m, kin.d, jac, None, kin.d.xpos[kin.gripper] + kin.d.xmat[kin.gripper].reshape(3, 3) @ TIP, kin.gripper)
        J = jac[:, kin.dof[:4]] * 1000 * np.pi / 180  # mm for each deg
        step = np.clip(np.linalg.lstsq(np.c_[J[:, 0], J[:, 1] - J[:, 3], J[:, 2] - J[:, 3]], off - left * J[:, 3], rcond=1e-3)[0], -15, 15)
        wrist = left - step[1] - step[2]
        if not kin.lo[3] <= q[3] + wrist <= kin.hi[3]:
            wrist = np.clip(q[3] + wrist, kin.lo[3], kin.hi[3]) - q[3]
            step = np.clip(np.linalg.lstsq(J[:, :3], off - wrist * J[:, 3], rcond=1e-3)[0], -15, 15)
            if np.abs(step).max() < .005 and abs(wrist) < .005:
                break
        q[:4] += [*step, wrist]
    return q


class Bench(table.Table):
    """The arm, a block and another one, for a few tries: begin() draws the next one."""
    bends = play = loaded = 0

    def __init__(self, rng):
        self.rng, kind = rng, rng.random()
        size = (48, 25.5, 8.5) + rng.normal(0, .5, 3) if kind < .6 else rng.uniform((44, 19, 7.5), (62, 28, 14))
        self.size = np.round(size, 1)
        self.white = rng.random() < .75
        self.things = [table.Thing(name, "white", tuple(self.size), 250, y, 0) for name, y in (("block", 0), ("other", 100))]
        self.camera, self.letters = "real" if table.calibrated() else "stand", {}
        super(table.Table, self).__init__(seed=int(rng.integers(1 << 30)))
        m = self.m
        self.at = {t.name: m.body(t.name).id for t in self.things}
        self.places = {n: m.jnt_qposadr[m.body_jntadr[b]] for n, b in self.at.items()}
        geoms = lambda what: [g for g in range(m.ngeom) if what(m.geom(g).name, m.body(m.geom_bodyid[g]).name)]
        self.fingers, self.blocks = geoms(lambda g, b: g.startswith("finger")), geoms(lambda g, b: b in self.at)
        self.clutter, self.row, self.weak = geoms(lambda g, b: g.startswith("clutter")), geoms(lambda g, b: g.startswith("row")), [m.joint(f"{j} gives").id for j in ARM]
        self.first = {k: getattr(m, k).copy() for k in ("body_mass", "body_inertia", "geom_rgba", "mat_rgba", "cam_pos", "cam_quat")}
        self.soft, self.bent = m.jnt_qposadr[self.weak], m.jnt_dofadr[self.weak]
        self.led = np.radians(np.r_[self._deg() + self.true, 20])
        self.hands = Hands(self, self.kin, self.clock)  # for the arm's own maths, and for the moves written by hand
        self.hands.kin.lo[4], self.hands.kin.hi[4], self.hands.kin.hi[0] = -135, 50, 65
        self.view = mujoco.Renderer(m, 2 * SIZE[1], 2 * SIZE[0])
        self.view.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        F, B = np.exp(self.lens[0]), self.lens[1]  # what the wrist's lens makes of the ray to each pixel, as eyes.Eye has it
        x, y = np.meshgrid(*[(np.arange(n) + .5) * CUT[2] + at - full / 2 for n, at, full in zip(SIZE, CUT, (table.WIDTH, table.HEIGHT))])
        rays = np.stack([x, y], -1) / F
        rays /= 1 + B * (rays ** 2).sum(-1, keepdims=True)
        self.low, high = rays.min((0, 1)), rays.max((0, 1))
        self.focal = np.array([2 * SIZE[0], 2 * SIZE[1]]) / (high - self.low)
        self.warp = np.float32((rays - self.low) * self.focal - .5)

    def furnish(self, spec):
        super().furnish(spec)
        for one in (spec.actuator("tack"), spec.body("finger"), spec.camera("side"), *[spec.joint(f"{j} gives") for j in ARM], *[spec.geom(name) for name in table.AROUND]):
            if one:  # table.py has the hand and the desk as they were measured. Here all that is drawn anew
                spec.delete(one)
        spec.option.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        rng, box, ball, d2 = self.rng, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtTexture.mjTEXTURE_2D
        o, seen = self.kin.origin / 1000, dict(contype=0, conaffinity=0, group=2)
        for mesh in spec.meshes:
            corners, faces = coarse(HERE.parent / "model" / "assets" / mesh.file, .0012 if mesh.file.startswith(("wrist_roll_f", "moving")) else .003)
            mesh.file, mesh.uservert, mesh.userface = "", corners.ravel(), faces.ravel().astype(np.int32)
        for name, im in dict(wood=wood(rng), room=room(rng), wall=room(rng)).items():
            texture = spec.add_texture(name=name, type=d2, width=im.shape[1], height=im.shape[0], nchannel=3)
            texture.data = im.tobytes()
            spec.add_material(name=name, specular=.3 * (name == "wood")).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        # the hand: round fingertips, one of them taped, the heel that it rests on when it is level, and how it gives way
        for g in [g for g in spec.geoms if g.name in ("finger_fixed", "finger_moving")]:
            spec.delete(g)
        for body, (pos, size) in PADS.items():
            spec.body(body).add_geom(name=f"finger_{body}", type=ball, pos=pos, size=size, group=3, condim=4, solref=[.004, 1], mass=0)
        hand, self.heel = spec.body("gripper"), rng.uniform(*HEEL)
        hand.add_geom(name="heel", type=box, pos=[.005, TIP[1] - self.heel / 1000 + .004, -.018], size=[.018, .004, .016], group=3, condim=3, friction=[.3, .005, .0001], mass=0)
        for joint in [spec.joint(name) for name in ARM]:
            joint.parent.add_joint(name=f"{joint.name} gives", type=mujoco.mjtJoint.mjJNT_HINGE, axis=joint.axis, pos=joint.pos, stiffness=17, damping=.15, frictionloss=0, armature=.001)
        hand.add_geom(name="tape", type=ball, pos=[-.0155, -.001, -.090], size=[.0058, .0085, .0165], euler=[0, -.12, 0], rgba=[.24, .15, .13, 1], mass=0, **seen)
        hand.add_geom(name="tape2", type=ball, pos=[-.0195, -.001, -.079], size=[.0085, .0095, .014], euler=[0, -.2, 0], rgba=[.24, .15, .13, 1], mass=0, **seen)
        for name, pos, size in (("mount", [0, .035, -.004], [.013, .022, .003]), ("plate", [0, .062, .006], [.016, .003, .018])):
            hand.add_geom(name=name, type=box, pos=pos, size=size, material="wrist_roll_follower_so101_v1_material", mass=0, **seen)
        # the blocks: their round edges are drawn, and stand on less than their whole end
        size, corner = self.size / 1000, rng.uniform(.002, .005)
        spec.add_mesh(name="block", uservert=rounded(size, corner, ROUND / 1000).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
        ink = [*rng.uniform(0, .8, 3), 1], [*rng.uniform(0, .8, 3), 1]
        for t in self.things:
            body = spec.body(t.name)
            for g in list(body.geoms):
                spec.delete(g)
            for k, less in enumerate(SMALLER):
                body.add_geom(name=f"{t.name}{k}", type=box, size=(self.size / 2 - less) / 1000, mass=np.prod(self.size) / 3e6, condim=4, solref=[.004, 1], solimp=[.98, .99, .001, .5, 2], group=3)
            body.add_geom(name=f"{t.name}_seen", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="block", mass=0, **seen)
            if self.white and rng.random() < .7:  # a domino's dots
                dot = lambda x, y, r, c: body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, size[2] / 2], size=[r, .0002, 0], rgba=c, mass=0, **seen)
                body.add_geom(type=box, pos=[0, 0, size[2] / 2], size=[.0006, size[1] * .38, .0002], rgba=[.1, .1, .1, 1], mass=0, **seen)
                for side, c in zip((-1, 1), ink):
                    n, (a, b) = rng.integers(0, 7), (size[0] * .13, size[1] * .25)
                    for i, j in {0: [], 1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (1, 1), (-1, 1), (1, -1)], 5: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)],
                                 6: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, -1), (0, 1)]}[int(n)]:
                        dot(side * size[0] / 4 + i * a, j * b, .0026, c)
        # what is only there to be seen: the desk's top, the room behind it, and whatever stands around
        w = spec.worldbody
        spec.geom("desk").rgba = [0, 0, 0, 0]
        spec.material("wood").texrepeat, spec.material("wood").texuniform = [rng.uniform(1.5, 4)] * 2, True
        ends = rng.uniform((-.3, -.55, .4, .4), (-.08, -.25, .9, .9))  # m from its base: behind it, right, ahead, left
        w.add_geom(name="top", type=box, material="wood", pos=o + [(ends[0] + ends[2]) / 2, (ends[1] + ends[3]) / 2, -.0151], size=[(ends[2] - ends[0]) / 2, (ends[3] - ends[1]) / 2, .015], **seen)
        for name, pos, turn in (("room", [-.75, 0, 0], [0, np.pi / 2, 0]), ("wall", [0, -.8, 0], [-np.pi / 2, 0, 0]), ("wall", [1.3, 0, 0], [0, -np.pi / 2, 0])):
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, material=name, pos=o + pos, euler=turn, size=[2, 2, .1], **seen)
        for k in range(5):
            w.add_geom(name=f"clutter{k}", type=box if k % 2 else mujoco.mjtGeom.mjGEOM_CYLINDER, size=rng.uniform(.008, .05, 3), pos=[0, 0, -1], **seen)
        for k in range(3):  # more of the row that the other one stands in
            w.add_geom(name=f"row{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="block", pos=[0, 0, -1], **seen)
        w.add_camera(name="side", pos=o + np.array(SIDE[:3]) / 1000, quat=table.facing(*self.axes(SIDE[3:6])))
        sits = table.calibrated()
        self.lens = sits[1][6:8] if sits else (np.log(table.HEIGHT / 2 / np.tan(np.radians(65 / 2))), 0)
        for light in list(spec.lights):
            spec.delete(light)
        w.add_light(name="lamp", pos=[.3, .3, 1.2], dir=[0, 0, -1], cutoff=28, castshadow=True)
        w.add_light(name="fill", pos=[-.5, -.8, 1.], dir=[.4, .6, -.8], cutoff=80, castshadow=False)
        spec.visual.global_.offwidth, spec.visual.global_.offheight, spec.visual.quality.shadowsize = 2 * SIZE[0], 2 * SIZE[1], 2048

    @staticmethod
    def axes(turn):
        """A camera's back and up, for facing()."""
        R = Rotation.from_rotvec(turn).as_matrix()
        return -R[:, 2], -R[:, 1]

    # --- how it moves ---

    def _build(self, boxes):
        super()._build(boxes)
        self.j, self.v = [np.array([getattr(self.m.joint(j), what)[0] for j in MOTORS]) for what in ("qposadr", "dofadr")]

    def _run(self, dt):
        self.owed += dt
        n = int(self.owed / STEP + .5)
        for k in range(0, n, 5):
            steps, d, m = min(5, n - k), self.d, self.m
            goal = np.array([self._model(j, self.goal[j]) for j in MOTORS])
            self.led = np.clip(self.led, goal - self.play, goal + self.play)  # the gears' teeth
            d.ctrl[:] = self.led
            m.dof_frictionloss[self.v[:5]] = self.friction + self.loaded * np.abs(d.actuator_force[:5])
            mujoco.mj_step(m, d, steps)
            self.owed, self.t = self.owed - steps * STEP, self.t + steps * STEP
        self.before, self.seen = self.seen, np.degrees(self.d.qpos[self.j])

    def _deg(self):
        return np.degrees(self.d.qpos[self.j[:5]]) - self.true

    def gap(self):
        return 14.5 + 73 * self.d.qpos[self.j[5]]

    def _raw(self, m, q=None):
        q = np.degrees(self.d.qpos[self.m.joint(m).qposadr[0]]) if q is None else q
        return super()._raw(m, q + np.degrees(self.d.actuator_force[5] * self.bends / 73) * (m == "gripper"))

    def joints(self):
        """What its encoders say: 5 angles (deg) and the jaws' opening (mm)."""
        return np.r_[self._deg(), self.gap() + self.d.actuator_force[5] * self.bends]

    def tell(self, goal, seconds=.04):
        """The next goals, 5 angles (deg) and the jaws' opening (mm), and time goes by until then."""
        was, goal = self.told, np.asarray(goal, float)
        self.told = np.r_[goal[:5], SHUT if goal[5] < SHUTS else goal[5]]
        jaw = lambda mm: self.calibration["gripper"].range_min + (np.degrees((mm - 14.5) / 73) + 10) * 4096 / 360
        for s in np.linspace(0, 1, round(seconds / .01) + 1)[1:]:
            now = was + s * (self.told - was)
            self.goal = {**{j: (v * 4095 / 360 + (c.range_min + c.range_max) / 2) for j, v in zip(ARM, now) for c in [self.calibration[j]]},
                         "gripper": jaw(self.told[5] if self.told[5] == SHUT else now[5])}
            self._run(.01)

    # --- where things are: the truth, and what the arm believes ---

    def tool(self):
        """Where the fixed finger's tip really is, how the gripper is turned (a matrix), its pitch and roll."""
        R, tip = self.d.xmat[self.jaws].reshape(3, 3).copy(), self.tip()
        return tip, R, float(np.degrees(np.arctan2(R[2, 2], -R[:2, 2] @ tip[:2] / np.hypot(*tip[:2])))), float(self._deg()[4])

    def lies(self, name="block"):
        """A block's middle (mm) and how it is turned: its long side, its narrow one, and up when it lies flat."""
        b = self.at[name]
        return self.d.xpos[b] * 1000 - self.kin.origin, self.d.xmat[b].reshape(3, 3).copy()

    def lowest(self, name="block"):
        """How far over the desk its lowest point is (mm)."""
        at, B = self.lies(name)
        return at[2] - max(np.abs(B[2]) @ (self.size / 2 - less) for less in SMALLER)

    def touching(self, name="block"):
        """Which fingers touch it."""
        pads, d = {self.m.geom(f"finger_{b}").id: b for b in PADS}, self.d
        return {pads[g] for c in d.contact[:d.ncon] for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)) if g in pads and self.m.geom_bodyid[o] == self.at[name]}

    def presses(self, name="block"):
        """N with which it presses on the desk, or the fingertips do if it lies flat."""
        m, d, total, f = self.m, self.d, 0, np.zeros(6)
        desk, parts = m.geom("desk").id, set(self.blocks) if self.skill == "stand" else set(self.fingers)
        for i in range(d.ncon):
            pair = {d.contact[i].geom1, d.contact[i].geom2}
            if desk in pair and pair & parts and (self.skill == "grip" or m.geom_bodyid[(pair - {desk}).pop()] == self.at[name]):
                mujoco.mj_contactForce(m, d, i, f)
                total += f[0]
        return total

    # --- a new try ---

    def draw(self, what, rng):
        return rng.uniform(*TOUCH[what])

    def begin(self, skill, rng=None, high=None, cameras=None, askew=None, along=None, calm=False):
        """Sets up a try at a skill. For measuring: high: how much higher the hand is than it believes (mm). cameras: how far both are from where they were (mm).
        askew: how far what it holds leans (deg). calm: all that wasn't given is as good as on the real arm. Returns False if this one can't be."""
        rng = rng or self.rng
        m, d, kin, L, W, H = self.m, self.d, self.kin, *self.size
        self.skill, self.along, self.said = skill, 0., []
        mujoco.mj_resetData(m, d)
        self.owed, self.dice = 0., rng
        self._material(rng)
        self._look(rng, calm, cameras)
        # what is known of the block: about its size
        self.about = self.size + rng.normal(0, .7, 3)
        side, e = rng.uniform(-35, 45), LOOKS["hand"]
        if skill == "grip":
            r = rng.uniform(170, 290)  # further out the hand leans, and then one finger is higher than the other
            at, turn = r * np.array([np.cos(np.radians(side)), np.sin(np.radians(side))]), rng.uniform(0, 180)
            self.along = 0. if rng.random() < .6 else rng.uniform(0, HOLD - L / 2) if along is None else along
            off, u = rng.uniform(-1, 1, 2), np.radians(turn + 90)
            off *= 25 * np.sqrt(rng.random()) / max(np.hypot(*off), .3)
            hand, z, tilt = at + off, rng.uniform(30, 80), 0
            roll = min((turn + 90 - side + 132) % 180 - 132, 46) + rng.uniform(-25, 25)
            roll, opening = float(np.clip(roll, -132, 47)), W + rng.uniform(10, 24)
        else:
            r = rng.uniform(295, 350)  # any nearer the wrist can't bend far enough for a level hand
            hand, turn, roll, opening = r * np.array([np.cos(np.radians(side)), np.sin(np.radians(side))]), side + 90, -90 + rng.normal(0, 2), W + 4
            lean = np.r_[rng.uniform(-12, 12) if askew is None else askew * rng.choice([-1, 1]) + rng.normal(0, 1), rng.normal(0, 1.5)]  # of what it holds, if the hand were level
            hold = max(HOLD, L / 2, self.heel + 6) + rng.uniform(-1, 3)  # over its lower end
            z = hold + (rng.uniform(20, 60) if calm or rng.random() < .6 else rng.uniform(0, 20))  # it may be down there already, and lean
            tilt = 90 + rng.uniform(-6, 2)
        q = self.hands.posed(hand, z, tilt, roll, opening)
        if q is None or self.hands.hits(q) or skill == "grip" and abs(self.hands.hangs(at, 0, min((turn + 90 - side + 132) % 180 - 132, 46), W) + 5) > 3:  # one finger would be too high there
            return False
        # how far off the arm is from where it believes it is: joint offsets that amount to that here
        wrong = np.r_[rng.normal(0, e[0]), rng.normal(0, e[1]), rng.uniform(*e[2]), rng.normal(0, e[3]), rng.normal(0, e[4])] * (.4 if calm else 1)
        wrong[2] = high if high is not None else 0 if calm else wrong[2]
        should, really = (kin.fk(q)[0] + wrong[:3], pitch(kin, q) + wrong[3], q[4] + wrong[4]), q.copy()
        for _ in range(4):  # it sags under its own weight, and its joints don't see that either. The real arm is calibrated for it
            self.true = kin.offsets + really - q
            d.qpos[self.j] = np.radians(np.r_[q + self.true, np.degrees((opening - 14.5) / 73)])
            mujoco.mj_forward(m, d)
            d.qpos[self.soft] = -d.qfrc_bias[self.bent] / m.jnt_stiffness[self.weak]
            mujoco.mj_forward(m, d)
            tip, _, bend, _ = self.tool()
            really = solve(kin, kin.fk(really)[0] + should[0] - tip, pitch(kin, really) + should[1] - bend, should[2], really)
        self.told = np.r_[q + kin.gravity(q) / self.spring, opening]
        self.led = np.radians(np.r_[self.told[:5] + self.true, np.degrees((opening - 14.5) / 73)])
        self.around(*hand, rng)
        flat = lambda deg: [np.cos(np.radians(deg) / 2), 0, 0, np.sin(np.radians(deg) / 2)]
        mujoco.mj_forward(m, d)
        if skill == "grip":
            self.put("block", [*at, H / 2 + .1], flat(turn))
            a = rng.uniform(0, 2 * np.pi)
            other = at + rng.uniform(75, 140) * np.array([np.cos(a), np.sin(a)])
            self.put("other", [*other, H / 2 + .1], flat(rng.uniform(0, 180)))
        else:
            tip, R, *_ = self.tool()
            up, out = R[:, 1], -R[:, 2]  # as the level hand holds it: its long side up, and its broad side to the arm
            B = np.c_[up, np.cross(-out, up), -out] if rng.random() < .5 else np.c_[-up, np.cross(-out, -up), -out]
            stands = Rotation.from_rotvec(np.radians(lean[0]) * R[:, 0]) * Rotation.from_rotvec(np.radians(lean[1]) * out)  # upright, but for what it leans
            B = stands.as_matrix() @ B
            grip = tip + (opening / 2 + OPEN) * R[:, 0] + rng.uniform(-6, -2) * out
            down = np.sign(B[2, 0]) * B[:, 0]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, B.ravel())
            self.put("block", grip - (hold - L / 2) * down, quat)
            foot, beside = (grip - (hold - L / 2) * down)[:2], np.array([np.cos(np.radians(side)), np.sin(np.radians(side))])
            if rng.random() < .4:
                far = 0
                for k in range(rng.integers(1, 5)):
                    far += rng.uniform(17, 24)
                    where = [*(foot + far * beside + rng.normal(0, 2) * np.array([-beside[1], beside[0]])), L / 2 + .1]
                    turned = (Rotation.from_euler("z", side + rng.normal(0, 4), degrees=True) * Rotation.from_euler("y", -90, degrees=True)).as_quat(scalar_first=True)
                    if not k:
                        self.put("other", where, turned)
                    else:
                        m.geom_pos[self.row[k - 1]], m.geom_quat[self.row[k - 1]] = (where + kin.origin) / 1000, turned
            else:
                a = np.radians(side + rng.uniform(-100, 100))  # not under the hand
                self.put("other", [*(foot + rng.uniform(80, 150) * np.array([np.cos(a), np.sin(a)])), H / 2 + .1], flat(rng.uniform(0, 180)))
            m.body_gravcomp[self.at["block"]] = 1  # until the jaws have it
            stay = d.qpos[self.places["block"]:][:7].copy()
            for k in range(30):
                self.tell(np.r_[self.told[:5], SHUT], .01)
                if len(self.touching()) < 2:
                    d.qpos[self.places["block"]:][:7] = stay
                    d.qvel[self.m.jnt_dofadr[self.m.body_jntadr[self.at["block"]]]:][:6] = 0
            m.body_gravcomp[self.at["block"]] = 0
        for _ in range(3):
            self.tell(self.told)
        self.others = self.lies("other")[1][2].copy()
        return skill == "grip" or len(self.touching()) == 2 and self.lowest() > .2

    def around(self, x, y, rng):
        """What stands around there, but not where the hand works, nor in front of the camera at the side."""
        m, seen = self.m, np.degrees(np.arctan2(SIDE[1] - y, SIDE[0] - x))
        for g in self.clutter:
            tall = m.geom_size[g, 1 if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER else 2]
            a, r = np.radians(seen + rng.uniform(40, 320)), rng.uniform(.1, .4) + m.geom_size[g, 0]
            m.geom_pos[g] = self.kin.origin / 1000 + [x / 1000 + r * np.cos(a), y / 1000 + r * np.sin(a), tall]
            m.geom_rgba[g] = [*rng.uniform(0, 1, 3), rng.random() < .5]

    def put(self, name, at, quat):
        q = self.places[name]
        self.d.qpos[q:q + 3], self.d.qpos[q + 3:q + 7] = (np.asarray(at) + self.kin.origin) / 1000, quat
        mujoco.mj_forward(self.m, self.d)

    def _material(self, rng):
        """How things touch and how the servos are, this time."""
        m, dense, k = self.m, self.draw("dense", rng), 57.3
        for name in ("body_mass", "body_inertia"):
            getattr(m, name)[:] = self.first[name]
            getattr(m, name)[[*self.at.values()]] *= dense
        m.geom_friction[self.blocks, 0] = m.geom_friction[m.geom("desk").id, 0] = self.draw("desk", rng)
        for g in self.fingers:
            m.geom_friction[g] = [self.draw("taped" if m.geom_bodyid[g] == self.jaws else "smooth", rng), self.draw("turns", rng), .0001]
        self.spring = self.draw("spring", rng) * np.ones(5)
        self.friction, self.play = self.draw("sticks", rng) * rng.uniform(.7, 1.3, 5), np.radians(np.r_[self.draw("play", rng) * rng.uniform(.5, 1, 5), 0])
        self.loaded, self.bends, jaws, spins = [self.draw(k, rng) for k in ("loaded", "bends", "squeeze", "spins")]
        gain = k * np.r_[self.spring, 1 / (1 / jaws + self.bends / k * 73)]  # the motor's spring and the fingers' own
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = gain, -gain, [0] * 5 + [-.04 * gain[5]]
        m.actuator_forcerange[5] = np.array([-1, 1]) * self.draw("most", rng)
        m.dof_damping[self.v[:5]], self.late = spins * k, spins / self.spring[0] + .02
        m.jnt_stiffness[self.weak] = self.draw("gives", rng) * rng.uniform(.8, 1.2, 5) * k
        self.on = dict.fromkeys(MOTORS, True)
        mujoco.mj_setConst(m, self.d)

    def _look(self, rng, calm, cameras):
        """The colours, the light, and where the cameras are."""
        m, first = self.m, self.first
        m.geom_rgba[:], m.mat_rgba[:] = first["geom_rgba"], first["mat_rgba"]
        cream = np.clip([.93, .89, .74] * rng.uniform(.8, 1.08, 3) * rng.uniform(.85, 1.05), 0, 1)
        for i in range(m.nmat):
            name = m.material(i).name
            if name.endswith("_material"):
                m.mat_rgba[i, :3] = rng.uniform(.03, .15) if name.startswith("sts") else cream
        m.mat_rgba[m.material("moving_jaw_so101_v1_material").id, :3] = np.clip(cream * rng.uniform(.95, 1.15, 3), 0, 1)
        white = np.clip(np.array([.93, .92, .87]) * rng.uniform(.88, 1.06, 3), 0, 1) if self.white else rng.uniform((.6, .1, .15), (1, .6, .7)) if rng.random() < .7 else rng.uniform(0, 1, 3)
        for g in [*(m.geom(f"{name}_seen").id for name in self.at), *self.row]:
            m.geom_rgba[g, :3] = white
        m.geom_pos[self.row, 2] = -1
        for name in ("tape", "tape2"):
            m.geom_rgba[m.geom(name).id, :3] = np.array([.24, .15, .13]) * rng.uniform(.5, 1.6) if rng.random() < .85 else cream
        lamp, fill = m.light("lamp").id, m.light("fill").id
        m.light_pos[lamp] = rng.uniform((-.4, -.7, .8), (1., .9, 1.7))
        aim = np.array([.25, 0, 0]) + rng.normal(0, .1, 3) - m.light_pos[lamp]
        m.light_dir[lamp], m.light_diffuse[lamp], m.light_diffuse[fill] = aim / np.linalg.norm(aim), rng.uniform(.35, .85), rng.uniform(0, .4)
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = rng.uniform(.12, .42), rng.uniform(0, .25)
        for name in ("wrist", "side"):
            i, (mm, deg) = m.camera(name).id, LOOKS[name]
            off, turn = rng.normal(0, mm / 2, 3), rng.normal(0, deg / 2, 3)
            if calm:
                off, turn = off * .4, turn * .4
            if cameras:
                off += cameras * (v := rng.normal(size=3)) / np.linalg.norm(v)
            m.cam_pos[i] = first["cam_pos"][i] + off / 1000
            m.cam_quat[i] = (Rotation.from_quat(first["cam_quat"][i], scalar_first=True) * Rotation.from_rotvec(np.radians(turn))).as_quat(scalar_first=True)
            m.cam_sensorsize[i] = 2 * SIZE[0], 2 * SIZE[1]

    # --- what the policy gets to see ---

    def look(self):
        """Both pictures, BGR: the wrist's, and the side's around where the arm believes its fingertip to be."""
        out, w, h = [], *SIZE
        wrist, side = self.m.camera("wrist").id, self.m.camera("side").id
        self.m.cam_intrinsic[wrist] = [*self.focal, *(self.low * self.focal + [w, h])]
        self.view.update_scene(self.d, wrist)
        out.append(cv2.remap(self.view.render(), self.warp, None, cv2.INTER_LINEAR)[..., ::-1])
        (x, y), f = window(self.kin.fk(self._deg())[0]), np.exp(SIDE[6]) * 2 / AROUND[0]
        self.m.cam_intrinsic[side] = [f, f, *(-(np.array([table.WIDTH, table.HEIGHT]) / 2 - [x, y]) * 2 / AROUND[0] + [w, h])]
        self.view.update_scene(self.d, side)
        im = cv2.resize(self.view.render(), SIZE, interpolation=cv2.INTER_AREA)[..., ::-1].copy()
        c, r = x + (np.arange(w) + .5) * AROUND[0], y + (np.arange(h) + .5) * AROUND[0]
        im[:, (c < 0) | (c > table.WIDTH)], im[(r < 0) | (r > table.HEIGHT)] = 0, 0  # past the camera's own picture
        return [*out, im]

    def close(self):
        self.view.close()

    # --- how it went ---

    def well(self, still=False):
        """Whether it went well, by the truth, half a second later. still: whoever has driven it until now has left its goals as they should be."""
        for _ in range(12):
            self._run(.04) if still else self.tell(self.told)
        at, B = self.lies()
        if self.skill == "grip":
            return self.lowest() > 20 and len(self.touching()) == 2
        clear = np.linalg.norm(self.tip() - at) > 45 and not self.touching()
        still = abs(self.lies("other")[1][2] @ self.others) > .98
        return bool(abs(B[2, 0]) > .995 and abs(at[2] - self.size[0] / 2) < 2 and clear and still)


def cut(im, x, y, step):
    """SIZE pixels of a real camera's picture from (x, y) on, one for each `step` of its own, and black past its edge."""
    soft = cv2.GaussianBlur(im, (0, 0), step / 3.2)
    return cv2.warpAffine(soft, np.float32([[step, 0, x + (step - 1) / 2], [0, step, y + (step - 1) / 2]]), SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))


def window(tip):
    """Where the side's picture is cut out: its upper left corner (pixels)."""
    R, at = Rotation.from_rotvec(SIDE[3:6]).as_matrix(), np.array(SIDE[:3])
    x, y, z = (np.asarray(tip) + [0, 0, AROUND[1]] - at) @ R
    middle = np.exp(SIDE[6]) * np.array([x, y]) / z + [table.WIDTH / 2, table.HEIGHT / 2]
    return np.round(middle - np.array(SIZE) * AROUND[0] / 2)
