"""The gripper as a clamp, as hard as it did at MakeCU.

Its own limit stops it where the empty jaws meet, so it barely squeezes what it holds. setup() lowers that limit OVERDRIVE
steps, and clamping drives the jaw there, as MakeCU's real_arm.py did.

Full squeeze is about 85% load and heats the servo from 25 C to 50 C in a minute; at 60 C it lets go. So each clamp gets a
few seconds of it, then the squeeze follows the heat. How far the goal is past the jaw sets it, about 1.5% load a step
(these clones ignore Torque_Limit). Nothing eases the squeeze if tick() stops being called.
"""
import time

OVERDRIVE = 500  # steps past the calibrated closed end
# MakeCU's, over LeRobot's 500 / 250 / 25
GRIP = {"Max_Torque_Limit": 800, "Protection_Current": 400, "Overload_Torque": 80}
OPEN = 75  # steps: 39 are 5 mm at the jaw's tip, and the first 35 or so only undo the squeeze's flex
FULL_S = (1, 5)  # full squeeze on each clamp: at least, and at most while cooler than HOT_C
COOL_C, HOT_C, MAX_C = 44, 48, 53  # the squeeze grows below the first, shrinks from the second, is least from the third
DEPTH = (8, 40)  # steps the goal stays past the jaw while holding: least, most
GENTLE = 16  # and at most for what a full squeeze would crush: with 8 a full cup slipped out


def setup(bus):
    """The registers a hard clamp needs. Turns the gripper's torque off if any has to change."""
    for reg, v in (GRIP | {"Min_Position_Limit": bus.calibration["gripper"].range_min - OVERDRIVE}).items():
        for _ in range(5):  # a write right after the torque went off can get lost. Without this limit the jaws don't shut: the servo ignores a goal beyond it
            if bus.read(reg, "gripper", normalize=False, num_retry=3) == v:
                break
            bus.disable_torque(["gripper"])
            bus.write(reg, "gripper", v, normalize=False)
            time.sleep(.1)
        else:
            raise RuntimeError(f"the gripper's servo doesn't take {reg} = {v}")


def undo_setup(bus):
    """Puts back the limit bringup.py and goto.py expect. Call with the gripper's torque off."""
    bus.write("Min_Position_Limit", "gripper", bus.calibration["gripper"].range_min, normalize=False)


class Gripper:
    def __init__(self, bus):
        self.bus, self.cal = bus, bus.calibration["gripper"]
        self.closed = self.read("Goal_Position") < self.read("Present_Position") - DEPTH[0] // 2
        self.least = self.cal.range_min - OVERDRIVE  # the furthest it asks for
        self.squeezed = None  # when the full squeeze began, None once it is over
        self.depth, self.last, self.due = DEPTH[0], 0, 0
        self.gentle, self.full = False, FULL_S

    def read(self, reg):
        return self.bus.read(reg, "gripper", normalize=False, num_retry=3)

    def goal(self, steps):
        self.bus.write("Goal_Position", "gripper", steps, normalize=False, num_retry=3)

    def __str__(self):
        return (f"gripper {'clamped' if self.closed else 'open'}, {self.read('Present_Temperature')} C, load "
                f"{abs(self.read('Present_Load')) / 10:.0f}%, jaw at {self.read('Present_Position')}")

    def hold(self):
        """Keeps what the jaws have just touched with little squeeze, for what a full one would crush."""
        self.closed, self.gentle, self.squeezed, self.depth, self.due = True, True, None, GENTLE, 0

    def again(self, full=FULL_S):
        """Squeezes what it holds with full force once more, for that long."""
        self.goal(self.least)
        self.squeezed, self.full = time.monotonic(), full

    def toggle(self):
        self.closed, self.gentle = not self.closed, False
        if self.closed:
            self.bus.enable_torque(["gripper"], num_retry=3)  # in case it overheated and let go
            self.goal(self.least)
            self.squeezed = time.monotonic()
        else:
            self.goal(min(self.cal.range_max, self.read("Present_Position") + OPEN))
            self.squeezed = None

    def tick(self):
        if self.squeezed:
            t = time.monotonic() - self.squeezed
            if t > self.full[1] or t > self.full[0] and self.read("Present_Temperature") >= HOT_C:
                self.squeezed, self.depth, self.last, self.due = None, DEPTH[1], 0, 0
        elif self.closed and time.monotonic() > self.due:
            self.due = time.monotonic() + 3
            temp = self.read("Present_Temperature")
            if temp >= MAX_C:
                self.depth = DEPTH[0]
            elif temp >= HOT_C and temp >= self.last:
                self.depth = max(DEPTH[0], round(self.depth * 0.7))
            elif temp <= COOL_C:
                self.depth = min(GENTLE if self.gentle else DEPTH[1], self.depth + 1)
            self.last = temp
            self.goal(max(self.least, self.read("Present_Position") - self.depth))
