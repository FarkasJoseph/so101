"""SO-101 bring-up: checks the arm end to end, from the USB port to moving all joints to a commanded pose.

    uv run bringup.py                 # finds the port, reads LeRobot's calibration file for --id makecu
    uv run bringup.py --no-motion     # checks 1-4 only: torque stays off and nothing moves
    uv run bringup.py --port COM11 --id makecu

  1. port      the servo board's USB serial port
  2. motors    all six servos answer as STS3215s, on one firmware
  3. health    supply voltage, temperature, alarm flags, and how long one read of all six takes
  4. calib     the motors hold the calibration file's homing offsets and limits, and every joint is inside its range
  5. encoders  torque off: move each joint by hand, and each reading must change
  6. hold      torque on: the arm holds where it is
  7. ready     all joints at once to READY, then how far each ended from its target
  8. joints    each joint +-JOG_DEG from READY and back
  9. gripper   open and close
 10. return    back to the starting pose, then torque off

Torque goes on only after you type yes. If anything stops a move (Ctrl+C, a bus error), the arm holds its last
target and asks you to support it before torque goes off, because a limp arm falls.
"""
import argparse
import json
import math
import sys
import time

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from serial.tools import list_ports

MOTORS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3, "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}
ARM = list(MOTORS)[:5]
STS3215 = 777  # the model number an STS3215 answers a ping with
USB_VIDS = {0x1A86: "WCH CH340/CH343", 0x0403: "FTDI"}  # the USB serial chips on SO-101 servo boards
VOLTS = (10.0, 13.0)  # a 12 V supply; the servos read 0.1 V steps
MAX_TEMP_C = 50  # the servos shut down at 60
ALARMS = {0: "voltage", 1: "encoder", 2: "overheat", 3: "overcurrent", 5: "overload"}  # Status register bits

# LeRobot's SO101Follower writes P 16, D 32 on every connect. The MakeCU arm's 12 V clones barely follow at P 16; 160
# is their factory gain, and D 16 stopped them oscillating while holding (MakeCU system-1/arm/bringup/results.md)
P_GAIN, D_GAIN = 160, 16
HZ = 50
SPEED = 25  # deg/s on average, peaking at pi/2 times that; the gripper's % open per second
SETTLE_S = 1.0  # hold the target this long before measuring the error
MARGIN_DEG = 5  # targets stay this far inside each joint's calibrated range
TOL = (2.0, 5.0)  # error at a target: PASS up to the first, WARN up to the second (deg, or % for the gripper)
# LeRobot's calibration pose: upper arm vertical, forearm and gripper level and pointing forward
READY = dict.fromkeys(ARM, 0.0)
JOG_DEG = 15
HAND_DEG, HAND_S = 10, 60  # the encoder step wants each joint moved this far by hand, within this long

results = []


def report(step, status, detail):
    results.append((step, status, detail))
    print(f"  {status:4s}  {detail}")


def grade(err):
    return "PASS" if abs(err) <= TOL[0] else "WARN" if abs(err) <= TOL[1] else "FAIL"


def find_port():
    ports = [p for p in list_ports.comports() if p.vid in USB_VIDS]
    for p in ports:
        print(f"  {p.device}: {USB_VIDS[p.vid]} ({p.description})")
    if len(ports) == 1:
        report("port", "PASS", f"using {ports[0].device}")
        return ports[0].device
    report("port", "FAIL", "no servo board found: check the USB cable" if not ports else
           "several servo boards: pick one with --port")


def check_motors(bus):
    found = {m: bus.ping(m, num_retry=2) for m in MOTORS}
    missing = [m for m, model in found.items() if model is None]
    if len(missing) == len(MOTORS):
        report("motors", "FAIL", "no servo answers: is the 12 V supply plugged in and switched on?")
        return False
    if missing:
        report("motors", "FAIL", f"no answer from {', '.join(f'{m} (id {MOTORS[m]})' for m in missing)}: "
                                 "check its cable, then the daisy chain before it")
        return False
    if wrong := {m: model for m, model in found.items() if model != STS3215}:
        report("motors", "FAIL", f"not STS3215 ({STS3215}): {wrong}")
        return False
    major, minor = bus.sync_read("Firmware_Major_Version"), bus.sync_read("Firmware_Minor_Version")
    firmware = {f"{major[m]}.{minor[m]}" for m in MOTORS}
    report("motors", "PASS" if len(firmware) == 1 else "WARN",
           f"all six answer as STS3215, firmware {', '.join(sorted(firmware))}")
    return True


def check_health(bus):
    volts, temps = bus.sync_read("Present_Voltage"), bus.sync_read("Present_Temperature")
    status = bus.sync_read("Status")
    for m in MOTORS:
        alarms = [name for bit, name in ALARMS.items() if status[m] >> bit & 1]
        print(f"  {m:14s} {volts[m] / 10:4.1f} V  {temps[m]:3d} C  {', '.join(alarms) or 'no alarms'}")
    v = [volts[m] / 10 for m in MOTORS]
    report("health", "PASS" if VOLTS[0] <= min(v) and max(v) <= VOLTS[1] else "FAIL",
           f"supply {min(v):.1f}-{max(v):.1f} V (want {VOLTS[0]:g}-{VOLTS[1]:g})")
    report("health", "PASS" if max(temps.values()) <= MAX_TEMP_C else "FAIL",
           f"hottest {max(temps.values())} C (want under {MAX_TEMP_C})")
    report("health", "FAIL" if any(status.values()) else "PASS",
           "alarm flags set (listed above)" if any(status.values()) else "no alarm flags")
    times = []
    for _ in range(100):
        t = time.perf_counter()
        bus.sync_read("Present_Position", normalize=False)
        times.append((time.perf_counter() - t) * 1000)
    report("health", "PASS" if max(times) < 1000 / HZ else "WARN",
           f"reading all six takes {sum(times) / len(times):.1f} ms on average, {max(times):.1f} ms at worst "
           f"(a {HZ} Hz loop has {1000 // HZ} ms)")


def check_calibration(bus, path):
    """True if the motors match the file. Limits that differ are written back from the file, since only LeRobot's
    calibration and code like MakeCU's gripper overdrive change them; homing offsets that differ mean a wrong file."""
    on_motors = bus.read_calibration()
    offsets = [m for m in MOTORS if on_motors[m].homing_offset != bus.calibration[m].homing_offset]
    if offsets:
        report("calib", "FAIL", f"homing offsets differ from {path.name} on {', '.join(offsets)}: wrong --id, or "
                                f"run lerobot-calibrate --robot.type=so101_follower --robot.port={bus.port} "
                                f"--robot.id={path.stem}")
        return False
    for m in MOTORS:
        for reg, ours, theirs in (("Min_Position_Limit", bus.calibration[m].range_min, on_motors[m].range_min),
                                  ("Max_Position_Limit", bus.calibration[m].range_max, on_motors[m].range_max)):
            if ours != theirs:
                bus.write(reg, m, ours, normalize=False)
                report("calib", "WARN", f"{m} {reg} was {theirs}, put back to the file's {ours}")
    raw, deg = bus.sync_read("Present_Position", normalize=False), bus.sync_read("Present_Position")
    for m in MOTORS:
        c = bus.calibration[m]
        unit = "%" if m == "gripper" else " deg"
        print(f"  {m:14s} {deg[m]:+7.1f}{unit}  raw {raw[m]:4d}  range {c.range_min}-{c.range_max}")
    if outside := outside_range(bus):
        report("calib", "FAIL", f"outside the calibrated range: {', '.join(outside)}. Move it in by hand")
        return False
    report("calib", "PASS", f"motors match {path.name}, every joint inside its range")
    return True


def outside_range(bus):
    """Joints past their calibrated range, which the first command with torque on would snap back."""
    raw = bus.sync_read("Present_Position", normalize=False)
    return [m for m in MOTORS if not bus.calibration[m].range_min <= raw[m] <= bus.calibration[m].range_max]


def check_encoders(bus):
    seen = {m: (v, v) for m, v in bus.sync_read("Present_Position").items()}
    print(f"  Torque is off. Move every joint, gripper too, at least {HAND_DEG} deg by hand. Ctrl+C skips.")
    end = time.time() + HAND_S
    try:
        while time.time() < end:
            now = bus.sync_read("Present_Position")
            seen = {m: (min(lo, now[m]), max(hi, now[m])) for m, (lo, hi) in seen.items()}
            moved = {m for m, (lo, hi) in seen.items() if hi - lo >= HAND_DEG}
            print("\r  " + "  ".join(f"{m} {'ok' if m in moved else '..'}" for m in MOTORS), end="", flush=True)
            if len(moved) == len(MOTORS):
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    print()
    still = [m for m in MOTORS if seen[m][1] - seen[m][0] < HAND_DEG]
    report("encoders", "PASS" if not still else "WARN",
           "every joint's reading followed the hand" if not still else f"not seen moving: {', '.join(still)}")


def clip(bus, target):
    """Each target kept MARGIN_DEG inside its joint's calibrated range (the gripper's 0-100% is clipped by LeRobot)."""
    out = {}
    for m, v in target.items():
        c = bus.calibration[m]
        half = (c.range_max - c.range_min) / 2 * 360 / 4095 - MARGIN_DEG
        out[m] = v if m == "gripper" else max(-half, min(half, v))
    return out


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
        tick += 1 / HZ
        time.sleep(max(0.0, tick - time.perf_counter()))
    end = bus.sync_read("Present_Position", list(target))
    return {m: end[m] - target[m] for m in target}


def report_errors(step, what, errors):
    for m, e in errors.items():
        report(step, grade(e), f"{what}: {m} ended {e:+.2f}{'%' if m == 'gripper' else ' deg'} from its target")


def run_motion(bus):
    """Steps 6-10. Returns normally with torque off; on any exception the arm holds and the caller drops torque."""
    for m in MOTORS:
        bus.write("P_Coefficient", m, P_GAIN)
        bus.write("D_Coefficient", m, D_GAIN)
    rest = bus.sync_read("Present_Position")
    bus.sync_write("Goal_Position", rest)
    bus.enable_torque()
    time.sleep(1.0)
    now = bus.sync_read("Present_Position")
    report_errors("hold", "held 1 s", {m: now[m] - rest[m] for m in MOTORS})

    report_errors("ready", "to READY", move(bus, READY))

    for m in ARM:
        worst = max((move(bus, READY | {m: d})[m] for d in (JOG_DEG, -JOG_DEG, 0)), key=abs)
        report("joints", grade(worst), f"{m} +-{JOG_DEG} deg and back: worst {worst:+.2f} deg from target")

    report_errors("gripper", "open", move(bus, {"gripper": 60}))
    report_errors("gripper", "closed", move(bus, {"gripper": 5}))

    report_errors("return", "to the starting pose", move(bus, rest))
    bus.disable_torque()
    print("  torque off")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="the servo board's serial port (default: found by its USB chip)")
    ap.add_argument("--id", default="makecu", help="lerobot-calibrate's --robot.id for this arm (default makecu)")
    ap.add_argument("--no-motion", action="store_true", help="stop after the calibration check; torque stays off")
    args = ap.parse_args()

    print("[1/10] port")
    port = args.port or find_port()
    if port is None:
        return summary()
    path = HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{args.id}.json"
    if not path.exists():
        report("calib", "FAIL", f"no calibration file {path}: run lerobot-calibrate --robot.type=so101_follower "
                                f"--robot.port={port} --robot.id={args.id}")
        return summary()
    cal = {m: MotorCalibration(**c) for m, c in json.loads(path.read_text()).items()}
    norm = {m: MotorNormMode.RANGE_0_100 if m == "gripper" else MotorNormMode.DEGREES for m in MOTORS}
    bus = SerialMotorsBus(port, {m: Motor(i, "sts3215", norm[m]) for m, i in MOTORS.items()}, cal)
    bus.connect(handshake=False)  # check_motors does the handshake's checks, one motor at a time
    try:
        print("[2/10] motors")
        if not check_motors(bus):
            return summary()
        print("[3/10] health")
        check_health(bus)
        print(f"[4/10] calib ({path})")
        if any(bus.sync_read("Torque_Enable").values()):
            input("  Torque is on (left by another program). Support the arm, then press Enter: it goes limp. ")
        bus.disable_torque()
        if not check_calibration(bus, path) or args.no_motion:
            return summary()
        if any(s == "FAIL" for _, s, _ in results):
            print("Not moving: fix the failures above first.")
            return summary()
        print("[5/10] encoders")
        check_encoders(bus)

        print("[6-10] motion")
        print("  Next, torque goes on and the arm holds where it is. Put it in its rest pose first. It then moves to\n"
              "  READY (upper arm vertical, forearm pointing forward about 40 cm out), jogs each joint "
              f"{JOG_DEG} deg,\n  opens and closes the gripper, and comes back here.")
        if input("  Is the space around the arm clear? Type yes to go: ").strip() != "yes":
            print("  Not moved.")
            return summary()
        if outside := outside_range(bus):
            report("hold", "FAIL", f"outside the calibrated range: {', '.join(outside)}. Move it in by hand")
            return summary()
        try:
            run_motion(bus)
        except BaseException as e:
            print(f"\n  Stopped: {type(e).__name__} {e}. The arm is holding its last target.")
            input("  Support the arm, then press Enter: torque goes off and it goes limp. ")
            report("motion", "FAIL", f"stopped by {type(e).__name__}")
    finally:
        bus.disconnect(disable_torque=True)
    return summary()


def summary():
    print("\nSummary")
    for step, status, detail in results:
        print(f"  {status:4s}  {step:9s} {detail}")
    failed = sum(s == "FAIL" for _, s, _ in results)
    print(f"{failed} failed, {sum(s == 'WARN' for _, s, _ in results)} warnings")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
