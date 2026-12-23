"""The sim world: an SO-101 at a table with coloured cubes and pads, and an expert that does what it is told.

Physics runs on the CPU, one MjData per environment, at 10 actions a second. Nothing here draws anything: an episode is
only joint angles and object poses, and render.py turns those into images on the GPU whenever they are needed.

An action is what you would send the real arm: six goal positions, in radians here. The servos are springs, like the real
arm's: STIFFNESS is the 0.5 N.m per degree measured on it at a servo gain (P) of 160. The real gearboxes stick two to four
times as hard as FRICTION does here.
"""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).parent
MODEL = ROOT.parent / "model" / "so101_new_calib.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HZ, DT = 10, 0.005  # actions a second, physics timestep
STIFFNESS, DAMPING, FRICTION = 28.6, 0.8, 0.12  # N.m/rad, N.m.s/rad, N.m
CUBE, PAD = 0.012, 0.024  # half sizes, m
NCUBE = NPAD = 3
COLORS = {"red": (.85, .10, .10), "green": (.10, .62, .15), "blue": (.10, .25, .90), "yellow": (.95, .80, .10),
          "purple": (.55, .15, .75), "orange": (1., .45, .05)}
NAMES = list(COLORS)
OPEN, SHUT = .55, -.17  # gripper joint: 54 mm apart at the tips, and shut
HOVER, GRASP, DROP = .060, .0105, .017  # heights of the point between the fingertips over the table, m
CLEAR = .007  # the open gripper comes down with the cube this far from the finger that doesn't move
REST = np.array([.18, 0, .070])  # where the arm waits. Much higher and the wrist can't point down
PAN_X = .0388  # the shoulder_pan axis


def build(spec=None):
    """The scene as an MjSpec. The arm's meshes don't collide: boxes on the fingers do, since MuJoCo would use a jaw's
    convex hull, which fills the gap between the fingers."""
    spec = spec or mujoco.MjSpec.from_file(str(MODEL))
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.classname.name == "collision":
            spec.delete(g)
    spec.option.timestep, spec.option.integrator = DT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone, spec.option.impratio, spec.option.noslip_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, 3
    box = mujoco.mjtGeom.mjGEOM_BOX
    grip = dict(type=box, group=3, friction=[1.5, .02, .001], condim=4, solref=[.01, 1], mass=0)
    gripper, jaw = spec.body("gripper"), spec.body("moving_jaw_so101_v1")
    gripper.add_geom(name="finger_fixed", pos=[-.01125, 0, -.087], size=[.0015, .007, .017], euler=[0, -.10, 0], **grip)
    gripper.add_geom(name="finger_fixed_back", pos=[-.021, 0, -.068], size=[.007, .007, .025], euler=[0, -.25, 0], **grip)
    jaw.add_geom(name="finger_moving", pos=[-.0103, -.0665, .0188], size=[.0015, .0155, .007], euler=[0, 0, -.08], **grip)
    jaw.add_geom(name="finger_moving_back", pos=[-.003, -.052, .0188], size=[.006, .022, .007], euler=[0, 0, -.12], **grip)
    gripper.add_site(name="grasp", pos=[.0035, 0, -.0935])  # between the fingertips when they hold a cube
    for j in JOINTS:
        joint, act = spec.joint(j), spec.actuator(j)
        joint.damping, joint.frictionloss = [DAMPING * .5, 0, 0], FRICTION
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = STIFFNESS, -STIFFNESS, -DAMPING * .5
    w = spec.worldbody
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[.6, .6, .1], rgba=[.82, .80, .77, 1], friction=[1, .005, .0001])
    for i in range(NPAD):
        w.add_body(name=f"pad{i}", mocap=True).add_geom(name=f"pad{i}", type=box, size=[PAD, PAD, .0005], contype=0, conaffinity=0)
    for i in range(NCUBE):
        b = w.add_body(name=f"cube{i}", pos=[.2, .1 * i, CUBE])
        b.add_freejoint(name=f"cube{i}")
        b.add_geom(name=f"cube{i}", type=box, size=[CUBE] * 3, mass=.012, friction=[1, .01, .001], condim=4, solref=[.01, 1])
    w.add_light(pos=[.35, .35, 1.1], dir=[-.15, -.3, -1], diffuse=[.7] * 3, castshadow=True)
    w.add_camera(name="front", pos=[.46, 0, .48], fovy=32.9, quat=look_at([.46, 0, .48], [.195, 0, 0]))
    gripper.add_camera(name="wrist", pos=[.004, -.075, -.030], fovy=80, quat=look_at([.004, -.075, -.030], [.004, 0, -.105], up=[0, -1, 0]))
    return spec


def look_at(pos, target, up=(0, 0, 1)):
    z = np.subtract(pos, target).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.c_[x, np.cross(z, x), z].ravel())
    return q


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def make_model():
    spec = build()
    for g in list(spec.geoms):  # physics needs no visuals
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(g)
    spec.memory = 2 ** 20  # bytes for each table to work in. It uses 0.3 MB; MuJoCo would set aside 15, for hundreds of tables
    return spec.compile()


def layout(rng, cubes, pads):
    """Random spots for the cubes and pads the arm can reach, none crowding another: (cube xy + yaw, pad xy)."""
    while True:
        spots = []
        for i in range(len(cubes) + len(pads)):
            for _ in range(60):
                r, a = rng.uniform(.125, .235), rng.uniform(-.95, .95)
                p = np.array([PAN_X + r * np.cos(a), r * np.sin(a)])
                gap = .056 if i < len(cubes) else .052
                if all(np.linalg.norm(p - s) > gap for s in spots):
                    spots.append(p)
                    break
        if len(spots) == len(cubes) + len(pads):
            yaw = rng.uniform(-np.pi / 4, np.pi / 4, len(cubes))
            return np.c_[spots[:len(cubes)], yaw], np.array(spots[len(cubes):])


class Env:
    """One table: the arm, three cubes and three pads."""

    def __init__(self, model):
        self.m, self.d, self.ik = model, mujoco.MjData(model), mujoco.MjData(model)
        self.grasp = model.site("grasp").id
        self.cq = np.array([model.joint(f"cube{i}").qposadr[0] for i in range(NCUBE)])
        self.body = [model.body(f"cube{i}").id for i in range(NCUBE)]
        self.lo, self.hi = model.actuator_ctrlrange.T
        self.arm = self._measure_arm()

    def reset(self, rng, cubes, pads, spots=None):
        """cubes, pads: colour indices, NCUBE and NPAD of them."""
        self.rng, self.cubes, self.pads = rng, list(cubes), list(pads)
        cube_xy, pad_xy = spots or layout(rng, cubes, pads)
        mujoco.mj_resetData(self.m, self.d)
        q = self.solve(REST + rng.uniform(-1, 1, 3) * [.04, .12, .015], rng.uniform(-.6, .6))
        q[5] = rng.uniform(SHUT, OPEN)
        self.d.qpos[:6] = self.d.ctrl[:] = q
        for a, (x, y, yaw) in zip(self.cq, cube_xy):
            self.d.qpos[a:a + 7] = [x, y, CUBE, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.mocap_pos[:] = np.c_[pad_xy, np.full(NPAD, .0005)]
        mujoco.mj_forward(self.m, self.d)
        self.goal = self.d.ctrl.copy()
        return self

    def step(self, action):
        """The goals ramp to `action` over a tenth of a second, much as a 50 Hz loop on the real arm would."""
        action = np.clip(action, self.lo, self.hi)
        n = round(1 / HZ / DT / 4)
        for k in range(1, 5):
            self.d.ctrl[:] = self.goal + (action - self.goal) * k / 4
            mujoco.mj_step(self.m, self.d, n)
        self.goal = action

    def state(self):
        return self.d.qpos.copy(), self.d.mocap_pos[:, :2].copy()

    def cube(self, i):
        return self.d.qpos[self.cq[i]:self.cq[i] + 3]

    def placed(self, i, j):
        """Cube i lies on pad j, let go of."""
        c = self.cube(i)
        return np.abs(c[:2] - self.d.mocap_pos[j, :2]).max() < PAD and c[2] < CUBE + .004 and not self.held(i)

    def held(self, i):
        """Cube i is between the closed fingers. A cube near them in the air can be nowhere else, even if it sits crooked."""
        off = self.d.site_xmat[self.grasp].reshape(3, 3).T @ (self.cube(i) - self.d.site_xpos[self.grasp])
        near = .025 if self.cube(i)[2] > .03 else .013
        return np.abs(off).max() < near and self.d.qpos[5] < .20 and self.goal[5] < .05

    def solve(self, pos, yaw):
        """Joint angles putting the grasp point at pos with the gripper pointing down, turned to yaw. The arm is two links
        in a vertical plane, so this is closed form, always elbow up; the second and third rounds take out the few mm the
        gripper sits off that plane. A pos out of reach gets something near it."""
        d, (S, L1, L2, L3, zero) = self.ik, self.arm
        q, aim = np.zeros(self.m.nq), np.array(pos, float)
        for _ in range(3):
            v = np.array([np.hypot(aim[0] - PAN_X, aim[1]), aim[2] + L3]) - S  # shoulder to wrist
            D = np.clip(np.linalg.norm(v), abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4)
            upper = np.arctan2(v[1], v[0]) + np.arccos((L1 ** 2 + D ** 2 - L2 ** 2) / (2 * L1 * D))
            elbow = S + L1 * np.array([np.cos(upper), np.sin(upper)])
            lower = np.arctan2(*(S + v * D / np.linalg.norm(v) - elbow)[::-1])
            t1, t2, t3 = np.array([upper, lower, -np.pi / 2]) - zero  # each link's turn from the zero pose, up is +
            q[:5] = -np.arctan2(aim[1], aim[0] - PAN_X), -t1, t1 - t2, t2 - t3, q[4]
            d.qpos[:] = q
            mujoco.mj_kinematics(self.m, d)
            R = d.site_xmat[self.grasp]
            q[4] = wrap(q[4] + yaw - np.arctan2(R[3], R[0]))
            aim += pos - d.site_xpos[self.grasp]
        return np.clip(q[:6], self.lo, self.hi)

    def _measure_arm(self):
        """The shoulder's place in the arm's plane, the links' lengths and their directions at the zero pose."""
        d = self.ik
        d.qpos[:] = 0
        mujoco.mj_kinematics(self.m, d)
        S, E, W = (d.xanchor[self.m.joint(j).id][[0, 2]] - [PAN_X, 0] for j in JOINTS[1:4])
        point = -d.site_xmat[self.grasp].reshape(3, 3)[[0, 2], 2]  # which way the gripper points
        reach = point @ (d.site_xpos[self.grasp][[0, 2]] - [PAN_X, 0] - W)
        zero = [np.arctan2(*v[::-1]) for v in (E - S, W - E, point)]
        return S, np.linalg.norm(E - S), np.linalg.norm(W - E), reach, np.array(zero)


class Expert:
    """Looks at where things are and says what the arm should do in the next tenth of a second. It keeps no plan, so it
    carries on from wherever the arm is, whoever put it there: that is what lets it correct a policy's mistakes. todo is a
    list of (cube, pad): the placements asked for, in order."""

    def __init__(self, env, todo, speed=.20):
        self.e, self.todo, self.speed, self.grip = env, list(todo), speed, env.goal[5]

    def current(self):
        """The first placement not done yet, or None."""
        return next(((i, j) for i, j in self.todo if not self.e.placed(i, j)), None)

    def yaw(self, xy, want, now):
        """The turn of the jaws nearest `now` that lines up with a cube turned `want`: any quarter turn will do."""
        best = [want + k * np.pi / 2 for k in range(-4, 5)]
        base = np.arctan2(xy[1], xy[0] - PAN_X)
        best = [b for b in best if abs(wrap(b - base)) < 1.3] or best
        return min(best, key=lambda b: abs(b - now))

    def act(self):
        e, d = self.e, self.e.d
        tip, R = d.site_xpos[e.grasp].copy(), d.site_xmat[e.grasp].reshape(3, 3)
        now = np.arctan2(R[1, 0], R[0, 0])
        job, grip, yaw = self.current(), OPEN, now
        if job is None:  # nothing left to do: rise, then go home
            goal = np.r_[tip[:2] if tip[2] < HOVER - .01 else REST[:2], REST[2]]
            yaw = now if tip[2] < HOVER - .01 else 0
        else:
            i, j = job
            cube, pad = e.cube(i), d.mocap_pos[j]
            if e.held(i):
                over = np.r_[pad[:2] + tip[:2] - cube[:2], HOVER]  # carried a little off centre, put down on centre
                far, grip = np.linalg.norm(over[:2] - tip[:2]), SHUT
                if far > .03 and tip[2] < HOVER - .012:
                    goal = np.r_[tip[:2], HOVER]
                elif far > .008:
                    goal = over
                else:
                    goal = np.r_[over[:2], DROP]
                    grip = OPEN if tip[2] < DROP + .004 else SHUT
            else:
                C = d.xmat[e.body[i]].reshape(3, 3)
                side = C[:, np.abs(C[2]).argmin()]  # whichever way up it lies, one of its sides faces along the table
                yaw = self.yaw(cube[:2], np.arctan2(side[1], side[0]), now)
                over = np.r_[cube[:2] - CLEAR * np.array([np.cos(yaw), np.sin(yaw)]), HOVER]
                far, skew = np.linalg.norm(over[:2] - tip[:2]), abs(wrap(now - yaw))
                low = tip[2] < cube[2] + CUBE + .012
                if far < .006 and skew < .12 and d.qpos[5] > .35 or low and far < .008:
                    goal = np.r_[over[:2], cube[2] - CUBE + GRASP]
                    grip = SHUT if tip[2] < goal[2] + .004 else OPEN
                else:
                    goal = np.r_[tip[:2], HOVER] if low else over
        # a step towards the goal round the shoulder's axis, so the arm never tries to pass through its own base
        polar = lambda p: np.array([np.hypot(p[0] - PAN_X, p[1]), np.arctan2(p[1], p[0] - PAN_X), p[2]])
        at, to = polar(tip), polar(goal)
        step = (to - at) * min(1, self.speed / HZ / max(np.linalg.norm((to - at) * [1, at[0], 1]), 1e-6))
        r, angle, z = at + step
        r = np.clip(r, .10, .25)  # pointing down, it reaches no further
        q = e.solve([PAN_X + r * np.cos(angle), r * np.sin(angle), z], now + np.clip(wrap(yaw - now), -.35, .35))
        q = d.qpos[:6] + np.clip(q - d.qpos[:6], -.35, .35)
        q[5] = self.grip = self.grip + np.clip(grip - self.grip, -.4, .4)
        return self.compensate(q)

    def compensate(self, q):
        """The goals that hold the arm at q against its own weight: past it by what the springs give."""
        d = self.e.ik
        d.qpos[:6] = q
        d.qvel[:] = 0
        mujoco.mj_forward(self.e.m, d)
        out = q.copy()
        out[:5] += d.qfrc_bias[:5] / STIFFNESS
        return out
