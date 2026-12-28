"""A simulated SO-101 that answers the same calls as the real one's bus, so arm.py, the skills and the labs can't tell.

It is wrong in the ways the real arm is: each joint's zero is about a degree off what calibrate.py thinks, the gearboxes
stick (half a degree or more of spring either way), and the servos are springs that sag under the arm's weight.

Time passes only when somebody waits: SimClock.sleep() runs the physics. A person's hands are simulated too. With torque
off someone is holding the arm where it was, and `bus.hand = leading(...)` has them take it somewhere.
"""
import json
import time

import mujoco
import numpy as np
from lerobot.motors import MotorCalibration
from scipy.optimize import least_squares

from arm import ARM, MOTORS, calibration_file
from kinematics import TIP, Kinematics

STEP = 0.002  # s of physics at a time
NM_PER_DEG, STALL = 0.43, 3.35  # the servos' spring at P 160, and the most N.m one gives: 100 % load
FRICTION, LOADED = 0.2, 0.2  # N.m: what the gearboxes take from a joint, give or take 40%, and more for each N.m that goes through them
SPIN = 0.0115  # N.m that turning takes from a motor, for each deg/s
GRIP_NM, GRIP_STALL = .39, 2.3  # the jaws' motor, by the load it reads: 79 % at first, and 1.2 % for each step that its goal is past where it is
HEATS, COOLS, REST = .7, 500, 41  # deg C a second under full load, how many s it takes to cool, and where that ends
DRAG = 8.4e-6  # deg for each (deg/s)^3: how far a servo falls behind a goal that moves, on top of what the above make of it
BUS_S = 0.001  # what a read or a write takes
JITTER, TORN = .02, .002  # deg that a reading wavers, and how often its high byte is from the moment before: 22.5 deg off if that was on the other side of a multiple of 256 steps
# A real servo that has stood still for DOZE_S only looks where it is every BLIND_S. So its next move starts blind: it pushes on
# until it sees that it has moved, and jumps up to 5 deg past its goal. Then it is awake
DOZE_S, BLIND_S = 20, .1
GAP0, GAP = 14.5, 73  # mm between the fingertips with the gripper joint at 0, and more per radian


class SimClock:
    """Stands in for the time module. fast=True: nobody waits for real."""

    def __init__(self, fast=False):
        self.t, self.fast, self.began, self.run, self.still = 0.0, fast, time.perf_counter(), lambda dt: None, lambda: False

    def perf_counter(self):
        return self.t

    monotonic = time = perf_counter

    def sleep(self, dt):
        late = time.perf_counter() - self.began - self.t
        if late > .2:  # somebody sat thinking at a prompt: carry on from now, don't rush to catch up
            self.began += late
        self.run(max(0.0, dt))
        self.t += max(0.0, dt)
        if not self.fast:
            time.sleep(max(0.0, self.began + self.t - time.perf_counter()))

    def think(self, seconds):
        """The program works something out for that long. Once nothing in the world moves any more there is nothing to simulate."""
        end = self.t + seconds
        while self.t < end - 1e-9 and not (self.fast and self.still()):
            self.sleep(min(.05, end - self.t))
        self.t = max(self.t, end)


def leading(path, seconds, grip=1.0, wobble=0.0, seed=0):
    """A hand that takes the ARM joints along path (rows of deg) in `seconds`, then holds them at its end. grip: N.m for
    each degree the arm lags behind it. wobble: deg of tremor."""
    path, rng = np.atleast_2d(np.asarray(path, float)), np.random.default_rng(seed)
    phase, began = rng.uniform(0, 6.28, (3, path.shape[1])), []

    def hand(t, q):
        began.append(t) if not began else None
        s = np.clip((t - began[0]) / max(seconds, 1e-6), 0, 1) * (len(path) - 1)
        at = np.array([np.interp(s, np.arange(len(path)), j) for j in path.T])
        shake = sum(np.sin(2 * np.pi * f * (t - began[0]) + p) for f, p in zip((.7, 1.9, 4.3), phase)) / 2
        return np.clip(grip * (at + wobble * shake - q), -3, 3)
    return hand


class SimBus:
    is_connected = is_calibrated = True
    wrist = None  # the line that its wrist turns about, as for Kinematics. None: the one in the calibration
    plays = None  # where in qpos and qvel joints are that give way like springs, how stiff they are, and how far each turns before its spring holds it (radians)

    def __init__(self, arm_id="makecu", clock=None, start=(0, -75, 60, 60, 0), pen=None, boxes=(), seed=0):
        """pen: how far a pen in the gripper sticks out past the jaw, and how far its tip is off to two sides: (35, 4, -3)
        mm. boxes: things on the desk, (x, y, width, depth, height) in mm in the work frame."""
        self.clock, rng = clock or SimClock(fast=True), np.random.default_rng(seed)
        self.dice = np.random.default_rng([seed, 1])
        self.heat = self.dice.uniform(30, 50)  # of the jaws' motor: the warmer, the less they squeeze
        self.clock.run, self.clock.still = self._run, lambda: np.abs(self.d.qvel).max() < .003
        self.kin = Kinematics.load(arm_id)  # what the lab thinks. The arm itself is off by true:
        self.true = self.kin.offsets + rng.normal(0, 1, 5) * [1, 1, 1, 1, .3]
        self.friction = FRICTION * rng.uniform(.6, 1.4, 5)
        file = calibration_file(arm_id)
        if file.exists():
            self.calibration = {m: MotorCalibration(**c) for m, c in json.loads(file.read_text()).items()}
        else:  # nobody has calibrated an arm here: ranges about like the author's
            self.calibration = {m: MotorCalibration(i, 0, 0, 2048 - h, 2048 + h) for (m, i), h in zip(MOTORS.items(), (1368, 1197, 1098, 1106, 2047, 757))}
        self.pen = None if pen is None else TIP * 1000 + [pen[1], pen[2], -pen[0]]
        self.t, self.owed, self.wet = 0.0, 0.0, -1.0
        self.ink, self.marks = [], []  # where the pen has touched the desk (mm), and where in that list each mark starts
        self.hand, self.held, self.watch = None, None, None
        self._build(boxes)
        self.other = {}  # registers nothing here depends on
        self.P, self.D = {m: 160 for m in MOTORS}, {m: 16 for m in MOTORS}
        self.on, self.goal = dict.fromkeys(MOTORS, False), {}
        self.d.qpos[self.j] = np.radians(np.r_[np.array(start, float) + self.true, 20])
        mujoco.mj_forward(self.m, self.d)
        self.goal = {m: self._raw(m) for m in MOTORS}
        self.seen, self.looks, self.moved = np.degrees(self.d.qpos[self.j]), rng.uniform(0, BLIND_S, 6), np.full(6, -DOZE_S)
        self.before = self.seen.copy()  # what the servos saw the moment before
        self.rest = self._deg()  # where a person holds the joints that are limp

    def _build(self, boxes):
        spec = (Kinematics(self.kin.offsets, axis=self.wrist) if self.wrist else self.kin).drawing()
        spec.option.timestep, spec.option.integrator = STEP, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        o = self.kin.origin / 1000
        spec.worldbody.add_geom(name="desk", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1], pos=[0, 0, o[2]])
        for i, (x, y, w, d, h) in enumerate(boxes):
            spec.worldbody.add_geom(name=f"box{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2000, d / 2000, h / 2000],
                                    pos=o + np.array([x, y, h / 2]) / 1000)
        if self.pen is not None:
            spec.body("gripper").add_geom(name="pen", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[.001, 0, 0], mass=.01,
                                          fromto=np.r_[TIP + [0, 0, .03], self.pen / 1000 + [0, 0, .001]])
        for m in MOTORS:
            spec.joint(m).frictionloss = self.friction[ARM.index(m)] if m != "gripper" else .1
            spec.joint(m).damping = [SPIN * 57.3 if m != "gripper" else .3, 0, 0]
            spec.actuator(m).ctrllimited, spec.actuator(m).forcerange = False, np.array([-1, 1]) * (GRIP_STALL if m == "gripper" else STALL)
        self.furnish(spec)
        spec.memory = 64 * 2 ** 20  # bytes to work in: with a dozen things on the desk MuJoCo's own 15 MB don't hold all contacts, and then it leaves some out
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.jaws, self.j = self.m.body("gripper").id, [self.m.joint(m).qposadr[0] for m in MOTORS]

    def furnish(self, spec):
        """For a world with more in it: agent/table.py adds things to pick up, and a camera."""

    # --- physics ---

    def _run(self, dt):
        """The next dt seconds."""
        d, m, j, five, jaw = self.d, self.m, self.j, self.j[:5], self.j[5]
        k = np.array([(GRIP_NM if i == "gripper" else NM_PER_DEG) * 57.3 * self.P[i] / 160 * self.on[i] for i in MOTORS])
        want, limp = np.array([self._model(i, self.goal[i]) for i in MOTORS]), np.array([not self.on[i] for i in ARM])
        m.actuator_gainprm[:6, 0], m.actuator_biasprm[:6, 1] = k, 0
        self.owed += dt
        while self.owed >= STEP / 2:
            self.owed, self.t = self.owed - STEP, self.t + STEP
            self.before[:] = self.seen
            now, speed, awake = np.degrees(d.qpos[j]), np.degrees(d.qvel[j]), self.t - self.moved < DOZE_S
            looks = awake | (self.t >= self.looks)
            self.moved[looks & (np.abs(now - self.seen) > np.where(awake, .02, .3))] = self.t
            self.seen[looks], self.looks[looks] = now[looks], self.t + BLIND_S
            m.actuator_biasprm[:6, 2], d.ctrl[:6] = -DRAG * speed ** 2 * k * awake, want - np.radians(self.seen)
            m.dof_frictionloss[five] = self.friction + LOADED * np.abs(d.actuator_force[:5] - SPIN * speed[:5])
            q = now[:5] - self.true
            d.qfrc_applied[five] = self.hand(self.t, q) if self.hand else np.clip(self.rest - q, -3, 3) * limp  # someone holds a limp arm up
            if self.hand:
                self.rest = q
            if self.held:  # something between the jaws: (width in mm, N per mm it is squeezed)
                squeeze = max(0, self.held[0] - self.gap())
                d.qfrc_applied[jaw] = .08 * self.held[1] * squeeze
            else:
                d.qfrc_applied[jaw] = 0
            self.heat += STEP * (HEATS * (d.actuator_force[5] / 2.9) ** 2 - (self.heat - REST) / COOLS)
            if self.plays:
                q, v, stiff, free = self.plays
                d.qfrc_applied[v] = stiff * np.clip(d.qpos[q], -free, free)
            mujoco.mj_step(m, d)
            if self.pen is not None and self.tip()[2] < .5:
                if self.t > self.wet + .1:  # the pen was up: a new mark
                    self.marks.append(len(self.ink))
                self.wet = self.t
                self.ink.append(self.tip()[:2])
        if self.watch:
            self.watch(self)

    def _deg(self):
        return np.degrees(self.d.qpos[self.j[:5]]) - self.true

    def gap(self):
        """mm between the fingertips."""
        return GAP0 + GAP * self.d.qpos[self.j[5]]

    def tip(self, d=None):
        """Where the pen's point, or the jaw's tip without one, really is (mm, work frame)."""
        d = d or self.d
        R, p = d.xmat[self.jaws].reshape(3, 3), TIP * 1000 if self.pen is None else self.pen
        return d.xpos[self.jaws] * 1000 + R @ p - self.kin.origin

    def dot(self):
        """The middle of the newest mark."""
        return np.mean(self.ink[self.marks[-1]:], 0) if self.ink else np.full(2, np.nan)

    def reach(self, point, q, joints=(0, 1, 2)):
        """The joint angles (deg) that really put the pen's point, or the jaw's tip, at `point`, moving only `joints` from
        q: where a person's hand would take it."""
        joints, d = list(joints), mujoco.MjData(self.m)
        p = TIP * 1000 if self.pen is None else self.pen

        def off(x):
            a = np.array(q, float)
            a[joints] = x
            d.qpos[self.j[:5]] = np.radians(a + self.true)
            mujoco.mj_kinematics(self.m, d)
            return d.xpos[self.jaws] * 1000 + d.xmat[self.jaws].reshape(3, 3) @ p - self.kin.origin - point
        out = np.array(q, float)
        out[joints] = least_squares(off, out[joints]).x
        return out

    def touching(self, name="desk"):
        """N between the arm and the desk or a box."""
        g, total, f = self.m.geom(name).id, 0, np.zeros(6)
        for i in range(self.d.ncon):
            if g in (self.d.contact[i].geom1, self.d.contact[i].geom2):
                mujoco.mj_contactForce(self.m, self.d, i, f)
                total += f[0]
        return total

    # --- LeRobot's units: steps of the encoder, degrees from mid-range, % open ---

    def _raw(self, m, q=None):
        c, q = self.calibration[m], np.degrees(self.d.qpos[self.j[list(MOTORS).index(m)]]) if q is None else q
        if m == "gripper":
            return round(c.range_min + (q + 10) * 4096 / 360)
        return round((c.range_min + c.range_max) / 2 + (q - self.true[ARM.index(m)]) * 4095 / 360)

    def _model(self, m, raw):
        c = self.calibration[m]
        if m == "gripper":
            return np.radians(np.clip((raw - c.range_min) * 360 / 4096 - 10, -40, 100))
        return np.radians((raw - (c.range_min + c.range_max) / 2) * 360 / 4095 + self.true[ARM.index(m)])

    def _norm(self, m, raw):
        c = self.calibration[m]
        if m == "gripper":
            return float(np.clip((raw - c.range_min) / (c.range_max - c.range_min) * 100, 0, 100))
        return (raw - (c.range_min + c.range_max) / 2) * 360 / 4095

    def _unnorm(self, m, v):
        c = self.calibration[m]
        if m == "gripper":
            return round(c.range_min + min(100, max(0, v)) / 100 * (c.range_max - c.range_min))
        return round(v * 4095 / 360 + (c.range_min + c.range_max) / 2)

    # --- the bus ---

    def _names(self, motors):
        return list(MOTORS) if motors is None else [motors] if isinstance(motors, str) else list(motors)

    def _get(self, reg, m):
        if reg == "Present_Position":
            i, noise = list(MOTORS).index(m), JITTER * self.dice.normal(size=2)
            was, now = self._raw(m, self.before[i] + noise[0]), self._raw(m, self.seen[i] + noise[1])
            return was & ~255 | now & 255 if self.dice.random() < TORN else now
        if reg == "Goal_Position":
            return self.goal[m]
        if reg == "Torque_Enable":
            return int(self.on[m])
        if reg in ("P_Coefficient", "D_Coefficient"):
            return (self.P if reg[0] == "P" else self.D)[m]
        if reg == "Present_Load":
            return round(self.d.actuator_force[list(MOTORS).index(m)] / (2.9 if m == "gripper" else STALL) * 1000)
        if reg == "Present_Temperature" and m == "gripper":
            return round(self.heat)
        c = self.calibration[m]
        return self.other.get((reg, m), {"Present_Temperature": 30, "Present_Voltage": 120, "Min_Position_Limit": c.range_min, "Max_Position_Limit": c.range_max}.get(reg, 0))

    def _set(self, reg, m, v):
        if reg == "Goal_Position":
            low = self._get("Min_Position_Limit", m)
            if low <= v <= self.calibration[m].range_max:  # a servo ignores a goal past its limits
                self.goal[m] = v
        elif reg == "Torque_Enable":
            if self.on[m] and not v:
                self.rest = self._deg()
            self.on[m] = bool(v)
        elif reg in ("P_Coefficient", "D_Coefficient"):
            (self.P if reg[0] == "P" else self.D)[m] = v
        else:
            self.other[reg, m] = v

    def sync_read(self, reg, motors=None, normalize=True, num_retry=0):
        self.clock.sleep(BUS_S)
        raw = {m: self._get(reg, m) for m in self._names(motors)}
        return {m: self._norm(m, v) for m, v in raw.items()} if normalize and reg.endswith("_Position") else raw

    def sync_write(self, reg, values, normalize=True, num_retry=0):
        self.clock.sleep(BUS_S)
        values = values if isinstance(values, dict) else dict.fromkeys(MOTORS, values)
        for m, v in values.items():
            self._set(reg, m, self._unnorm(m, v) if normalize and reg.endswith("_Position") else v)

    def read(self, reg, motor, normalize=True, num_retry=0):
        return self.sync_read(reg, [motor], normalize=normalize)[motor]

    def write(self, reg, motor, value, normalize=True, num_retry=0):
        self.sync_write(reg, {motor: value}, normalize)

    def enable_torque(self, motors=None, num_retry=0):
        self.sync_write("Torque_Enable", dict.fromkeys(self._names(motors), 1))

    def disable_torque(self, motors=None, num_retry=0):
        self.sync_write("Torque_Enable", dict.fromkeys(self._names(motors), 0))

    def connect(self, handshake=False):
        pass

    def disconnect(self, disable_torque=False):
        pass
