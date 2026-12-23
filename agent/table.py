"""The simulated arm at a desk with things on it, and a camera looking at them. The arm is labs/sim_arm.py's, so it is wrong
in the ways the real one is, and everything that moves it is the code that moves the real one.

Places are mm in the arm's work frame, as in kinematics.py: x ahead, y left, z up from the desk.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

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
    shape: str = "box"  # box, rod (lying down), disc, or pad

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
    def __init__(self, things, camera="stand", nudge=0., **sim):
        """nudge: how far the camera is from where CAMERAS says, in cm and degrees. Nobody is told: that is what
        calibrating is for."""
        self.things, self.camera, self.nudge, self.drawn, self.small = things, camera, nudge, {}, None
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
        at, to = np.array(at) + 10 * self.nudge * rng.normal(size=3), np.array(to) + 8 * self.nudge * rng.normal(size=3)
        w.add_camera(name="eye", pos=o + at / 1000, quat=facing(at - to, [0, 0, 1]), fovy=fovy)
        spec.body("gripper").add_camera(name="wrist", pos=[.004, -.075, -.030], quat=facing([0, -.075, .075], [0, -1, 0]), fovy=80)

    def picture(self):
        """What the camera sees, (720, 1280, 3), RGB."""
        self.eye.update_scene(self.d, "eye")
        return self.eye.render()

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
        for t in self.things:
            name, color, (long, wide, high) = f"/things/{t.name}", tuple(int(255 * c) for c in RGB[t.color]), np.array(t.size) / 1000
            if name not in self.drawn:
                self.drawn[name] = (scene.add_box(name, color, (long, wide, high)) if t.shape in ("box", "pad") else
                                    scene.add_cylinder(name, (wide if t.shape == "rod" else long) / 2, long if t.shape == "rod" else high, color))
            b = self.at[t.name]
            turn = self.d.geom_xmat[self.m.geom(t.name).id] if t.shape in ("rod", "disc") else self.d.xmat[b]
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, turn)
            self.drawn[name].position, self.drawn[name].wxyz = self.place(t.name) / 1000, q

    # --- the truth, for scoring only: nothing that drives the arm may look ---

    def place(self, name):
        """Where a thing's middle really is (mm)."""
        return self.d.xpos[self.at[name]] * 1000 - self.kin.origin

    def pixel(self, p):
        """Where a point (mm) really is in the picture."""
        c = self.m.camera("eye").id
        x, y, z = (np.asarray(p, float) / 1000 + self.kin.origin / 1000 - self.d.cam_xpos[c]) @ self.d.cam_xmat[c].reshape(3, 3)
        f = .5 * HEIGHT / np.tan(np.radians(self.m.cam_fovy[c]) / 2)
        return np.array([WIDTH / 2 - f * x / z, HEIGHT / 2 + f * y / z])
