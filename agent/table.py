"""The simulated arm at a desk with things on it, and a camera looking at them. The arm is labs/sim_arm.py's, so it is wrong
in the ways the real one is, and everything that moves it is the code that moves the real one.

Places are mm in the arm's work frame, as in kinematics.py: x ahead, y left, z up from the desk.
"""
import json
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parents[1] / "labs")]
from kinematics import TIP  # noqa: E402
from sim_arm import SimBus  # noqa: E402
from typist import KEYS, PLAIN, typed  # noqa: E402

RGB = {"red": (.80, .09, .09), "green": (.08, .55, .14), "blue": (.08, .22, .85), "yellow": (.95, .78, .08), "purple": (.50, .13, .70),
       "orange": (.98, .42, .04), "white": (.93, .93, .93), "black": (.08, .08, .09), "pink": (.95, .55, .65), "grey": (.55, .56, .58)}
WIDTH, HEIGHT = 1280, 720
KEY = 19  # mm from one key of the keyboard to the next
CAMERAS = {  # where, what it looks at (mm), and its field of view from top to bottom (deg)
    "stand": ((460, 0, 480), (195, 0, 0), 38),  # a webcam on a stand, half a metre up
    "laptop": ((620, 60, 215), (120, 30, 33), 44),  # the one in a laptop's lid, tipped forward 20 degrees
}  # and "real": both cameras where the real arm has them


@dataclass
class Thing:
    """Something on the desk. size: (long, wide, high) in mm, turned `turn` degrees. A pad is flat and stays put."""
    name: str
    color: str
    size: tuple
    x: float = 0
    y: float = 0
    turn: float = 0
    z: float = 0  # what it stands on
    shape: str = "box"  # box, rod (lying down), disc, pad, cup (open, thin and clear), keyboard, or chest: it has a drawer, that opens the way it is turned

    @property
    def grams(self):
        if self.shape == "cup":
            return 8
        volume = np.prod(self.size) * (np.pi / 4 if self.shape in ("rod", "disc") else 1)
        return min(40, volume / 1000 * .9)


def facing(back, up):
    """How to turn a camera whose back should point along `back`, as a quaternion."""
    z = np.array(back) / np.linalg.norm(back)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.c_[x, np.cross(z, x), z].ravel())
    return q


def calibrated():
    """How the real arm's cameras sit: the desk's as eyes.Eye takes it, the wrist's as eyes.carried() does. None until both are calibrated."""
    desk, wrist = [Path(__file__).parents[1] / "calibration" / name for name in ("eye.json", "wrist.json")]
    return (json.loads(desk.read_text())["camera"], json.loads(wrist.read_text())) if desk.exists() and wrist.exists() else None


def bent(focal, bend):
    """What a bent lens makes of a straight picture: that one's focal length (pixels) if it is to show all of it, and the row and column of each pixel in it."""
    x, y = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) / focal for n in (WIDTH, HEIGHT)])
    x, y = [v / (1 + bend * (x ** 2 + y ** 2)) for v in (x, y)]
    straight = min((n - 1) / np.ptp(v) for n, v in ((WIDTH, x), (HEIGHT, y)))
    return straight, tuple(np.rint(v * straight + (n - 1) / 2).astype(int) for n, v in ((HEIGHT, y), (WIDTH, x)))


def letter(c):
    """A picture of it, see-through around it."""
    return cv2.putText(np.zeros((64, 64, 4), np.uint8), c, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (240, 240, 245, 255), 4, cv2.LINE_AA)


class Table(SimBus):
    def __init__(self, things, camera="stand", **sim):
        self.things, self.camera, self.drawn, self.letters, self.text, self.lens = things, camera, {}, {}, "", None
        super().__init__(**sim)
        self.eye, self.glass = mujoco.Renderer(self.m, HEIGHT, WIDTH), mujoco.MjvOption()
        self.glass.geomgroup[4] = 1  # what is clear is only drawn for people: depth and outlines go through it
        self.at, self.named = {t.name: self.m.body(t.name).id for t in things}, {t.name: t for t in things}
        self.start = {name: self.place(name) for name in self.at}
        if any(t.shape == "keyboard" for t in things):
            self.keys, self.down, self.new, self.shift = [self.m.joint(f"key{i}").qposadr[0] for i in range(len(KEYS))], set(), set(), False
            self.letters = {self.m.geom(f"key{i}").id: key.upper() for i, key in enumerate(KEYS) if key in PLAIN}
            self.watch = self.listen

    def furnish(self, spec):
        box, geom = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom
        for g in list(spec.geoms):  # MuJoCo fills the gap between the jaws, so boxes on them do the touching
            if g.classname.name == "collision" and g.parent.name in ("gripper", "moving_jaw_so101_v1"):
                spec.delete(g)
        grip = dict(type=box, group=3, friction=[1.5, .02, .001], condim=4, solref=[.004, 1], mass=0)
        for body, name, pos, size, tilt in (
                ("gripper", "fixed", [-.01125, 0, -.087], [.0015, .007, .017], [0, -.10, 0]),
                ("gripper", "fixed_back", [-.021, 0, -.068], [.007, .007, .025], [0, -.25, 0]),
                ("moving_jaw_so101_v1", "moving", [-.0103, -.0665, .0188], [.0015, .0155, .007], [0, 0, -.08]),
                ("moving_jaw_so101_v1", "moving_back", [-.003, -.052, .0188], [.006, .022, .007], [0, 0, -.12])):
            if any(t.shape == "keyboard" for t in self.things) and "back" not in name:  # their ends are round, and on keys that matters
                pos, size = ([-.0108, 0, -.0942], [.004, .0055, .010]) if name == "fixed" else ([-.0105, -.0727, .0188], [.004, .010, .0055])
                grip = grip | dict(type=geom.mjGEOM_ELLIPSOID)
            spec.body(body).add_geom(name=f"finger_{name}", pos=pos, size=size, euler=tilt, **grip)
        spec.option.cone, spec.option.impratio, spec.option.noslip_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, 3
        w, o, rng = spec.worldbody, self.kin.origin / 1000, np.random.default_rng(7)
        for t in self.things:
            long, wide, high = np.array(t.size) / 2000
            pos, half = o + np.array([t.x, t.y, t.z + t.size[2] / 2]) / 1000, np.radians(t.turn) / 2
            body = w.add_body(name=t.name, pos=pos, quat=[np.cos(half), 0, 0, np.sin(half)])
            look = dict(name=t.name, rgba=[*RGB[t.color], 1])
            if t.shape == "pad":
                body.add_geom(type=box, size=[long, wide, high], contype=0, conaffinity=0, **look)
                continue
            if t.shape == "chest":
                body.pos[2] = o[2]
                self.chest(body, t.name, RGB[t.color])
                continue
            if t.shape == "keyboard":
                self.keyboard(body, long, wide, high)
                continue
            body.add_freejoint(name=t.name)
            if t.shape == "cup":
                self.cup(body, t)
                continue
            look |= dict(mass=t.grams / 1000, friction=[1, .01, .0005], condim=6, solref=[.004, 1])  # .0005: a pen rolls, but not for ever
            if t.shape == "rod":
                body.add_geom(type=geom.mjGEOM_CYLINDER, size=[high, long, 0], euler=[0, np.pi / 2, 0], **look)
            elif t.shape == "disc":
                body.add_geom(type=geom.mjGEOM_CYLINDER, size=[long, high, 0], **look)
            else:
                body.add_geom(type=box, size=[long, wide, high], **look)
        spec.geom("desk").rgba = [.80, .78, .75, 1]
        w.add_light(pos=[.35, .35, 1.1], dir=[-.15, -.3, -1], diffuse=[.7] * 3, castshadow=True)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = WIDTH, HEIGHT
        if self.camera == "real":
            desk, wrist = calibrated()
            straight, self.lens = bent(np.exp(wrist[6]), wrist[7])
            for body, name, at, sits, focal in ((w, "eye", o, desk, np.exp(desk[6])), (spec.body("gripper"), "wrist", TIP, wrist, straight)):
                R = Rotation.from_rotvec(sits[:3]).as_matrix()  # right, down, ahead
                body.add_camera(name=name, pos=at + np.array(sits[3:6]) / 1000, quat=facing(-R[:, 2], -R[:, 1]), fovy=2 * np.degrees(np.arctan(HEIGHT / 2 / focal)))
            return
        at, to, fovy = CAMERAS[self.camera]
        at, to = np.array(at) + 10 * rng.normal(size=3), np.array(to) + 8 * rng.normal(size=3)  # about 1 cm and 1 deg off, for calibrating to find
        w.add_camera(name="eye", pos=o + at / 1000, quat=facing(at - to, [0, 0, 1]), fovy=fovy)
        spec.body("gripper").add_camera(name="wrist", pos=[.0025, -.068, -.005], quat=facing([0, -.42, .91], [0, -1, 0]), fovy=65)  # on the arm makers' own mount

    def cup(self, body, t, sides=20, wall=.0006):
        """Open at its top, and narrower at its foot."""
        rim, foot, high = t.size[0] / 2000, t.size[0] * .31 / 1000, t.size[2] / 1000
        lean, long = np.arctan2(rim - foot, high), np.hypot(rim - foot, high) / 2
        look = dict(rgba=[*RGB[t.color], .3], group=4, mass=t.grams / 1000 / (sides + 1), friction=[.6, .01, .0005], condim=4, solref=[.004, 1])
        for a in np.arange(sides) * 2 * np.pi / sides:
            r, turn = (rim + foot) / 2, Rotation.from_euler("ZY", [a, lean]).as_quat()
            body.add_geom(name=t.name if not a else "", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[r * np.cos(a), r * np.sin(a), 0], quat=[turn[3], *turn[:3]],
                          size=[wall, rim * np.tan(np.pi / sides), long], **look)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, .001 - high / 2], size=[foot, .001, 0], **look)

    def chest(self, body, name, color):
        """7 x 7 x 4 cm. Its drawer comes out 45 mm, and has a fin on its front to pull it by."""
        def block(on, x0, x1, y0, y1, z0, z1, rgba, **more):  # mm
            lo, hi = np.array([x0, y0, z0]) / 1000, np.array([x1, y1, z1]) / 1000
            on.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(lo + hi) / 2, size=(hi - lo) / 2, rgba=[*rgba, 1], mass=.005, **more)
        wood, light = np.array(color) * .8, np.array(color)
        for box in ((-35, 35, -33, -30, 0, 36), (-35, 35, 30, 33, 0, 36), (-35, -32, -30, 30, 0, 36), (-35, 35, -33, 33, 36, 39)):
            block(body, *box, wood)
        drawer = body.add_body(name=f"{name}/drawer")
        drawer.add_joint(name=f"{name}/drawer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, .045], limited=True, frictionloss=1.5, damping=8)
        for box in ((-31, 36, -28, 28, 1, 3), (-31, 36, -28, -26, 3, 20), (-31, 36, 26, 28, 3, 20), (-31, -29, -26, 26, 3, 20), (36, 39, -32, 32, 1, 34)):
            block(drawer, *box, light)
        block(drawer, 39, 60, -2, 2, 14, 20, RGB["grey"])
        block(drawer, 58, 78, -4, 4, 4, 42, RGB["black"], name=f"{name}/fin", friction=[1, .01, .0005], condim=4, solref=[.004, 1])

    def keyboard(self, body, long, wide, high):
        """A mechanical one, that slopes up to the numbers. Its keys go down 4 mm."""
        box, yaw = mujoco.mjtGeom.mjGEOM_BOX, body.quat.copy()
        mujoco.mju_mulQuat(body.quat, yaw, [np.cos(.048), np.sin(.048), 0, 0])  # 5.5 deg
        body.add_geom(type=box, size=[long, wide, high], rgba=[.12, .12, .13, 1])
        for i, (x, row, w) in enumerate(KEYS.values()):
            cap = body.add_body(name=f"key{i}", pos=[(x - 6.5) * KEY / 1000, (2 - row) * KEY / 1000, high + .013 + (.0015, 0, -.001, -.0005, -.001)[row]])
            cap.add_joint(name=f"key{i}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-.004, 0], limited=True, stiffness=75, springref=.0047, damping=.3,
                          solref_limit=[.004, 1])
            look = dict(type=box, rgba=[.13, .14, .18, 1] if w == 1 or w > 3 else [.1, .75, .7, 1], friction=[.6, .01, .001], solref=[.004, 1])
            cap.add_geom(name=f"key{i}", size=[w * KEY / 2000 - .0033, .00725, .002], pos=[0, 0, -.002], mass=.0015, **look)  # narrower at the top
            cap.add_geom(size=[w * KEY / 2000 - .0008, .0087, .003], pos=[0, 0, -.007], mass=0, **look)

    # --- its keyboard, as typist.py's Keyboard has the real one. This computer has Sticky Keys on, and the email in front ---

    window = sticky = lambda self: True

    def pressed(self):
        new, self.new = self.new, set()
        return new

    def listen(self, _):
        """Turns what is pressed into text. A key counts from 2 mm down until it is back above 1.6."""
        now = {key for key, i in zip(KEYS, self.keys) if self.d.qpos[i] < (-.0016 if key in self.down else -.002)}
        for key in now - self.down:
            self.text, self.shift = typed(self.text, self.shift, key)
        self.new, self.down = self.new | now - self.down, now

    def shows(self, keys):
        """A person's hand that takes the fingertip onto these keys, one after another, to within a mm or two, until all have been down."""
        rng, began, off, lag = np.random.default_rng(5), self.t, np.zeros(3), self.gripper() * 1000 - self.tip()
        spots = [self.d.body(f"key{[*KEYS].index(key)}").xpos * 1000 - self.kin.origin + [*rng.normal(0, 1, 2), 0] for key in keys]
        first, self.text = self.tip() - [0, 0, 14], ""

        def to():
            i, s = divmod((self.t - began) / 3.4, 1)
            if s > .97 and set(keys) <= set(self.text):
                self.hand, self.text = None, ""
            was, spot = spots[int(i - 1) % len(keys)] if i else first, spots[int(i) % len(keys)]
            want = was + (spot - was) * min(1, s / .35) + [0, 0, np.interp(s, (.6, .75, .85, 1), (14, -15, -15, 14))]
            off[:] = np.clip(off + .006 * (want - self.tip()) * [1, 1, 0], -15, 15)  # it looks, and corrects
            return (want + lag + off) / 1000
        self.pull(to)

    def drawn_for(self, camera, *option):
        """What the renderer makes of a camera's view, as its lens bends it."""
        self.eye.update_scene(self.d, camera, *option)
        im = self.eye.render()
        return im[self.lens] if self.lens and camera == "wrist" else im

    def picture(self, camera="eye"):
        """What a camera sees, (720, 1280, 3), BGR: the one that looks at the desk, or the "wrist" one, for policy.py."""
        return self.drawn_for(camera, self.glass)[..., ::-1]

    def near(self):
        """1 / how far away (mm) everything in the desk camera's picture is."""
        self.eye.enable_depth_rendering()
        self.eye.update_scene(self.d, "eye")
        far = self.eye.render()
        self.eye.disable_depth_rendering()
        return .001 / np.maximum(far, .001)

    def disconnect(self, disable_torque=False):
        self.eye.close()  # on the thread that made it, or Python crashes on its way out

    def show(self, scene):
        """The things, on labs/view.py's page."""
        for g in np.flatnonzero(np.isin(self.m.body_rootid[self.m.geom_bodyid], [*self.at.values()])):
            name, size, color = f"/things/{g}", 2 * self.m.geom_size[g], tuple(int(255 * c) for c in self.m.geom_rgba[g, :3])
            if name not in self.drawn:
                self.drawn[name] = (scene.add_box(name, color, size) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else
                                    scene.add_cylinder(name, size[0] / 2, size[1], color))
                if g in self.letters:
                    scene.add_image(f"{name}/letter", letter(self.letters[g]), .012, .012, position=(0, 0, size[2] / 2 + .0002), wxyz=(0, 1, 0, 0))
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, self.d.geom_xmat[g])
            self.drawn[name].position, self.drawn[name].wxyz = self.d.geom_xpos[g] - self.kin.origin / 1000, q
        if self.letters:
            if "text" not in self.drawn:
                self.drawn["text"] = scene.add_label("/text", "", position=(.32, -.08, 0), font_screen_scale=1.5, anchor="top-center")
            self.drawn["text"].text = "\n".join(textwrap.fill(line, 50) for line in self.text.split("\n"))

    def gripper(self):
        """Where a hand would hold it (m)."""
        return self.d.site("gripperframe").xpos - self.kin.origin / 1000

    def pull(self, to):
        """A person's hand on the gripper, that wants it at to() (m) and turned as it is now. It pulls like a spring: 1 N for each mm
        it is off, 25 at most, and 0.1 N.m for each degree, 2 at most."""
        start, jp, jr = Rotation.from_quat(self.d.xquat[self.jaws], scalar_first=True), np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        most = lambda v, top: v * min(1, top / max(np.linalg.norm(v), 1e-9))

        def hand(t, q):
            off = (start * Rotation.from_quat(self.d.xquat[self.jaws], scalar_first=True).inv()).as_rotvec()
            mujoco.mj_jac(self.m, self.d, jp, jr, self.d.site("gripperframe").xpos, self.jaws)
            return (jp.T @ most(1000 * (to() - self.gripper()), 25) + jr.T @ most(5.7 * off, 2))[:5]
        self.hand = hand

    # --- the truth, for scoring only: nothing that drives the arm may look ---

    def place(self, name):
        """Where a thing's middle really is (mm)."""
        return self.d.xpos[self.at[name]] * 1000 - self.kin.origin

    def pulled(self, name):
        """How far a chest's drawer is open (mm)."""
        return self.d.joint(f"{name}/drawer").qpos[0] * 1000
