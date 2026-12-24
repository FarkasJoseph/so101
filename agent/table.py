"""The simulated arm at a desk with things on it, and a camera looking at them. The arm is labs/sim_arm.py's, so it is wrong
in the ways the real one is, and everything that moves it is the code that moves the real one.

Places are mm in the arm's work frame, as in kinematics.py: x ahead, y left, z up from the desk.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parents[1] / "labs")]
from sim_arm import SimBus  # noqa: E402

RGB = {"red": (.80, .09, .09), "green": (.08, .55, .14), "blue": (.08, .22, .85), "yellow": (.95, .78, .08), "purple": (.50, .13, .70),
       "orange": (.98, .42, .04), "white": (.93, .93, .93), "black": (.08, .08, .09), "pink": (.95, .55, .65), "grey": (.55, .56, .58)}
WIDTH, HEIGHT = 1280, 720
CAMERAS = {  # where, what it looks at (mm), and its field of view from top to bottom (deg)
    "stand": ((460, 0, 480), (195, 0, 0), 38),  # a webcam on a stand, half a metre up
    "laptop": ((620, 60, 215), (120, 30, 33), 44),  # the one in a laptop's lid, tipped forward 20 degrees
}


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
    shape: str = "box"  # box, rod (lying down), disc, pad, or chest: it has a drawer, that opens the way it is turned

    @property
    def grams(self):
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


class Table(SimBus):
    def __init__(self, things, camera="stand", **sim):
        self.things, self.camera, self.drawn, self.small = things, camera, {}, None
        super().__init__(**sim)
        self.eye = mujoco.Renderer(self.m, HEIGHT, WIDTH)
        self.at, self.named = {t.name: self.m.body(t.name).id for t in things}, {t.name: t for t in things}
        self.start = {name: self.place(name) for name in self.at}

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
            body.add_freejoint(name=t.name)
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
        at, to, fovy = CAMERAS[self.camera]
        at, to = np.array(at) + 10 * rng.normal(size=3), np.array(to) + 8 * rng.normal(size=3)  # about 1 cm and 1 deg off, for calibrating to find
        w.add_camera(name="eye", pos=o + at / 1000, quat=facing(at - to, [0, 0, 1]), fovy=fovy)
        spec.body("gripper").add_camera(name="wrist", pos=[.004, -.075, -.030], quat=facing([0, -.075, .075], [0, -1, 0]), fovy=80)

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

    def picture(self):
        """What the camera sees, (720, 1280, 3), BGR."""
        self.eye.update_scene(self.d, "eye")
        return self.eye.render()[..., ::-1]

    def wrist(self):
        """What the small camera on the gripper sees, (64, 64, 3), BGR. It is for policy.py."""
        if not self.small:
            self.small = mujoco.Renderer(self.m, 64, 64)
        self.small.update_scene(self.d, "wrist")
        return self.small.render()[..., ::-1]

    def disconnect(self, disable_torque=False):
        for r in filter(None, (self.eye, self.small)):  # on the thread that made them, or Python crashes on its way out
            r.close()

    def show(self, scene):
        """The things, on labs/view.py's page."""
        for g in np.flatnonzero(np.isin(self.m.body_rootid[self.m.geom_bodyid], [*self.at.values()])):
            name, size, color = f"/things/{g}", 2 * self.m.geom_size[g], tuple(int(255 * c) for c in self.m.geom_rgba[g, :3])
            if name not in self.drawn:
                self.drawn[name] = (scene.add_box(name, color, size) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else
                                    scene.add_cylinder(name, size[0] / 2, size[1], color))
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, self.d.geom_xmat[g])
            self.drawn[name].position, self.drawn[name].wxyz = self.d.geom_xpos[g] - self.kin.origin / 1000, q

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
