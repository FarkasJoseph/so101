"""The SO-101's six servos through LeRobot's bus, and smooth joint moves on it. Positions read and written through the
bus are LeRobot's: degrees from the middle of each joint's calibrated range, and % open for the gripper."""
import json
import math
import time

import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from serial.tools import list_ports

MOTORS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3, "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}
ARM = list(MOTORS)[:5]
USB_VIDS = {0x1A86: "WCH CH340/CH343", 0x0403: "FTDI"}  # the USB serial chips on SO-101 servo boards
# LeRobot's SO101Follower writes P 16, D 32 on every connect. The MakeCU arm's 12 V clones barely follow at P 16; 160
# is their factory gain, and D 16 stopped them oscillating while holding
P_GAIN, D_GAIN = 160, 16
HZ = 50
SPEED = 25  # deg/s on average, peaking at pi/2 times that; the gripper's % open per second
SETTLE_S = 1.0  # hold the target this long before measuring the error
MARGIN_DEG = 5  # targets stay this far inside each joint's calibrated range


class Steady:
    """For a bus: positions to rely on. A servo sends one in two bytes, and every few minutes one of the two is from the moment before. Then it is
    off by 256 steps, 22.5 deg, and that looks like a collision. So what has jumped since the last reading is read again, until two agree."""

    def sync_read(self, reg, motors=None, *, normalize=True, num_retry=0):
        was = self.__dict__.setdefault("was", {}).setdefault((reg, normalize), {})
        while True:
            now = super().sync_read(reg, motors, normalize=normalize, num_retry=num_retry)
            jumped = reg == "Present_Position" and any(abs(v - was.get(m, 1e9)) > (11 if normalize else 128) for m, v in now.items())
            was |= now
            if not jumped:
                return now

    def read(self, reg, motor, *, normalize=True, num_retry=0):
        if reg == "Present_Position":
            return self.sync_read(reg, [motor], normalize=normalize, num_retry=num_retry)[motor]
        return super().read(reg, motor, normalize=normalize, num_retry=num_retry)


class Bus(Steady, SerialMotorsBus):
    pass


def find_ports():
    return [p for p in list_ports.comports() if p.vid in USB_VIDS]


def calibration_file(arm_id):
    """lerobot-calibrate's file for this --robot.id."""
    return HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{arm_id}.json"


def make_bus(port, arm_id):
    """LeRobot's bus for the six servos with lerobot-calibrate's file for arm_id, connected, torque untouched."""
    cal = {m: MotorCalibration(**c) for m, c in json.loads(calibration_file(arm_id).read_text()).items()}
    norm = {m: MotorNormMode.RANGE_0_100 if m == "gripper" else MotorNormMode.DEGREES for m in MOTORS}
    bus = Bus(port, {m: Motor(i, "sts3215", norm[m]) for m, i in MOTORS.items()}, cal)
    bus.connect(handshake=False)
    return bus


def open_arm(port, arm_id):
    """make_bus on `port`, or on the only servo board plugged in, with torque off. Exits with the reason if the arm
    isn't ready: bringup.py says more."""
    if port is None:
        ports = find_ports()
        if len(ports) != 1:
            raise SystemExit("No servo board found: check the USB cable." if not ports else
                             f"Found {len(ports)} servo boards: pass --port. bringup.py lists them.")
        port = ports[0].device
    bus = make_bus(port, arm_id)
    if not bus.is_calibrated:
        bus.disconnect(disable_torque=False)
        raise SystemExit(f"The motors don't match {calibration_file(arm_id)}: run bringup.py.")
    if any(bus.sync_read("Torque_Enable").values()):
        input("Torque is on (left by another program). Support the arm, then press Enter: it goes limp. ")
    bus.disable_torque()
    return bus


def torque_on(bus, motors=MOTORS):
    """Gains set, then torque on, holding where the arm is. Returns that pose."""
    motors = list(motors)
    for m in motors:
        bus.write("P_Coefficient", m, P_GAIN, num_retry=3)
        bus.write("D_Coefficient", m, D_GAIN, num_retry=3)
    pose, raw = (bus.sync_read("Present_Position", normalize=n, num_retry=3) for n in (True, False))
    # a servo ignores a goal past its limits and keeps its last one, 0 after power-up: a joint resting past one holds at it
    goal = {m: max(c.range_min, min(c.range_max, raw[m])) for m, c in bus.calibration.items() if m in motors}
    bus.sync_write("Goal_Position", goal, normalize=False)
    if (got := bus.sync_read("Goal_Position", motors, normalize=False, num_retry=3)) != goal:
        raise RuntimeError(f"goals not taken, torque left off: wrote {goal}, read {got}")
    bus.enable_torque(motors, num_retry=3)
    return pose


def read_arm(bus, reg="Present_Position"):
    """The ARM joints' positions, or goals, as an array (deg)."""
    r = bus.sync_read(reg, ARM, num_retry=3)
    return np.array([r[j] for j in ARM])


def half_range(bus, m):
    """How far joint m may go either side of its zero: its calibrated half-range less MARGIN_DEG (deg)."""
    c = bus.calibration[m]
    return (c.range_max - c.range_min) / 2 * 360 / 4095 - MARGIN_DEG


def clip(bus, target):
    """Each target kept MARGIN_DEG inside its joint's calibrated range (the gripper's 0-100% is clipped by LeRobot)."""
    return {m: v if m == "gripper" else max(-half_range(bus, m), min(half_range(bus, m), v)) for m, v in target.items()}


def move(bus, target):
    """Every joint in target (deg, or % open for the gripper) there together on a cosine profile at about SPEED, held
    SETTLE_S, then each joint's error (reading minus target)."""
    target = clip(bus, target)
    start = bus.sync_read("Present_Position", list(target))
    n = max(1, round(max(abs(target[m] - start[m]) for m in target) / SPEED * HZ))
    tick = time.perf_counter()
    for k in range(1, n + round(SETTLE_S * HZ) + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * min(k / n, 1))
        bus.sync_write("Goal_Position", {m: start[m] + (target[m] - start[m]) * s for m in target})
        tick = max(tick + 1 / HZ, time.perf_counter())  # a late tick isn't made up for: that would jerk the arm
        time.sleep(max(0.0, tick - time.perf_counter()))
    end = bus.sync_read("Present_Position", list(target))
    return {m: end[m] - target[m] for m in target}
