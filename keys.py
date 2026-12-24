"""The arm's skills on keys, whatever window you are in. The arm holds where it is, and:

    F1    clamp the gripper, or open it about 5 mm. Not on nothing: that can wedge a finger in its socket
    F2    extend or retract the arm, the gripper at the same angle (up to about 45 deg down, where the wrist runs out)
    F3    F2 in DELAY_S seconds. F3 again before then cancels it
    F4    lower the gripper 3 inches straight down, or bring it back up
    F6    compliant, on or off: push the arm and it goes where you take it, and holds there

Any key stops a move, and F3's countdown. F2 then goes back, and F4 back up. F1 works in compliant; F2 and F4 end it. A
beep means a move was refused: out of reach, or it would hit the table or the arm itself. If that was F4 going up from
where you took the arm by hand, the next F4 goes down.

    uv run keys.py              # or double-click keys.cmd. Ctrl+C stops listening; the arm goes on holding
    uv run keys.py --release    # after Enter, the whole arm goes limp
"""
import argparse
import ctypes
import time
import winsound
from ctypes import wintypes

from arm import find_ports, make_bus, torque_on
from kinematics import Kinematics
from skills import HZ, Refused, gripper
from skills.compliant import compliant
from skills.moves import Moves

DELAY_S = 5
LOG_S = 10

user32 = ctypes.windll.user32
F1, F2, F3, F4, F6 = 0x70, 0x71, 0x72, 0x73, 0x75  # Windows' key codes, also the hotkeys' ids. F5 is left to browsers
MOD_NOREPEAT, WM_HOTKEY, PM_REMOVE = 0x4000, 0x0312, 1


def pressed():
    """The next of the keys pressed since RegisterHotKey, or None."""
    msg = wintypes.MSG()
    return msg.wParam if user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE) else None


def run(bus, kin):
    """Act on the keys for ever."""
    grip, moves = gripper.Gripper(bus), Moves(bus, kin)
    skill, giving = None, False  # the skill moving the arm, and whether that is compliant
    move_at = None  # when F3's move is due
    tick, log_at = time.perf_counter(), 0

    def say(what):
        print(f"{time.strftime('%H:%M:%S')}  {what}: {grip}", flush=True)

    while True:
        key = pressed()
        if key is None and move_at and time.monotonic() >= move_at and (giving or not skill):
            key = F2
        if key and skill and not giving:
            skill = move_at = None
            say("STOPPED")
        elif key == F1:
            grip.toggle()
            say("F1")
        elif key == F3:
            move_at = None if move_at else time.monotonic() + DELAY_S
            say(f"F3, moving in {DELAY_S} s" if move_at else "F3, cancelled")
        elif key == F6:
            skill, giving = (None, False) if giving else (compliant(bus, kin), True)
            say(f"F6, compliant {'on' if giving else 'off'}")
        elif key in (F2, F4):
            move_at = None if key == F2 else move_at
            skill, giving = moves.extend_retract() if key == F2 else moves.lower_raise(), False
            say("F2" if key == F2 else "F4")

        if skill:
            try:
                goals = next(skill, None)
            except Refused as why:
                goals = None
                winsound.MessageBeep(winsound.MB_ICONHAND)
                say(f"REFUSED, {why}")
            if goals is None:
                skill = None
            elif goals:
                bus.sync_write("Goal_Position", goals)
        grip.tick()
        if time.monotonic() > log_at and (giving or not skill):
            log_at = time.monotonic() + LOG_S
            say("compliant" if giving else "holding")
            if off := [m for m, on in bus.sync_read("Torque_Enable", num_retry=3).items() if not on]:
                if len(off) > 1:  # one can be a servo protecting itself. main() turns them back on where they are
                    raise ConnectionError("the servos lost power")
                print(f"WARNING torque is off on {', '.join(off)}", flush=True)

        tick = max(tick + 1 / HZ, time.perf_counter())  # a late tick isn't made up for: that would jerk the arm
        time.sleep(tick - time.perf_counter() if tick > time.perf_counter() else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="the servo board's serial port (default: the only one plugged in)")
    ap.add_argument("--id", default="makecu", help="lerobot-calibrate's --robot.id for this arm (default makecu)")
    ap.add_argument("--release", action="store_true", help="let go and turn torque off")
    args = ap.parse_args()
    if not args.release and not all(user32.RegisterHotKey(None, k, MOD_NOREPEAT, k) for k in (F1, F2, F3, F4, F6)):
        raise SystemExit("Another program has one of the keys (maybe another keys.py): close it first.")
    kin = Kinematics.load(args.id)
    ports = find_ports()
    if not args.port and len(ports) != 1:
        raise SystemExit(f"Found {len(ports)} servo boards: plug in one, or pass --port.")
    bus = make_bus(args.port or ports[0].device, args.id)
    try:
        if args.release:
            input("Support the arm and what it holds, then press Enter: it all goes limp. ")
            bus.disable_torque()
            gripper.undo_setup(bus)
            return
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000001)  # keeps the laptop from sleeping while this runs
        k32.SetConsoleMode(k32.GetStdHandle(-10), 0x1B7)  # quick edit off: selecting text in the window would freeze this
        print(__doc__.split("\n\n")[1], flush=True)
        while True:
            try:
                bus.is_connected or bus.connect(handshake=False)
                gripper.setup(bus)
                if off := [m for m, on in bus.sync_read("Torque_Enable").items() if not on]:  # the rest are holding
                    torque_on(bus, off)
                while pressed():  # while it was away
                    pass
                run(bus, kin)
            except ConnectionError as e:  # a bumped cable
                print(f"Lost the arm, trying again: {e}", flush=True)
                bus.disconnect(disable_torque=False)
                time.sleep(1)
    except KeyboardInterrupt:
        gripper.Gripper(bus).tick()  # eases a clamp: nothing watches its heat from here
        print("Not listening any more. The arm is still holding.")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
