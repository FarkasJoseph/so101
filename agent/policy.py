"""A small trained model that moves the arm by itself, so that the agent can hand it a job: pi/'s mini pi1. It gets a sentence
and two small pictures, one of the desk and one from the wrist, and says what the arm should do for the next 1.6 seconds, over
and over. It runs on the processor, in a fifth of a second.

It learned with its own two cameras, each in one place. Yours are elsewhere, so their pictures are redrawn: the desk as its own
camera would have seen it, and the wrist's so that the fingertips are where it had them. If your camera is on the left of the
wrist, where its own was on the right, it gets to see and to move everything in a mirror. The arm is its own mirror image.
"""
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from arm import ARM, read_arm
from eyes import Eye
from hands import Bumped, Refused, gap, steps
from skills import HZ

sys.path.append(str(Path(__file__).parents[1] / "pi"))
import data  # noqa: E402
import model  # noqa: E402

READY = np.array([0, -28, 32, 86, 3.])  # deg in the model's angles: where the arm was when it learned to begin
SMALL, WRIST = (128, 96), (64, 64)  # its pictures of the desk, and from the wrist
JAWS = 40  # mm between the fingertips for FINGERS
FINGERS = [(-11, 0, -104), (39, 0, -104), (0, 0, -50)]  # mm in the gripper's frame: the tips of the finger that stays and of the other one, and the hand
LONGEST = 12  # s for each thing on the list
FASTEST = 220  # deg/s. It turns its wrist that fast, and does worse when it may not
PUSHING = 10  # deg behind all it was told in the last 0.2 s: 14 of 16 simulated jobs stayed under 9, and the other two pushed on something


def own(at, to, up, high, size):
    """One of the cameras it learned with, as pi/world.py has them. high: what it sees from top to bottom (deg)."""
    z = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    x = np.cross(z, up) / np.linalg.norm(np.cross(z, up))
    return Eye([*Rotation.from_matrix(np.c_[x, np.cross(z, x), z]).as_rotvec(), *at, np.log(size[1] / 2 / np.tan(np.radians(high / 2)))], [0, 0, 0], size)


def follow(hands, goals, each, shut, fastest, sent):
    """Takes the arm along a model's goals, rows of 5 angles (deg) and the jaws' opening (mm), `each` seconds apart. Below `shut` mm
    the jaws clamp, and 11 mm further they open. fastest: deg/s, whatever the model says. sent: a deque of what the arm was told in the last 0.2 s."""
    grip, now, clamped = hands.grip, sent[-1] if sent else hands.at(), 0
    for *to, jaws in goals:
        to = np.clip(now + np.clip(to - now, -fastest * each, fastest * each), hands.kin.lo, hands.kin.hi)
        x, y, z = hands.kin.fk(to)[0]
        if z < hands.high(x, y) - 25:
            yield dict(zip(ARM, read_arm(hands.bus)))  # or it would go on pressing
            raise Bumped("policy: the model wanted to go through the desk, so the arm holds there")
        if jaws < shut and not grip.closed:
            hands.taken = read_arm(hands.bus)  # holding() goes by how the hand was turned then
            hands.squeeze()  # a real clamp, which looks after its own heat
        elif jaws > shut + 11:
            grip.closed, grip.squeezed, hands.held = False, None, None
            grip.goal(steps(jaws, grip.cal))
        clamped = grip.closed and clamped + each
        if clamped > .5 and z > hands.high(x, y) + 30 and not hands.held:
            hands.holding()  # it is carrying: from now on Stop doesn't open the jaws
        for s in np.linspace(0, 1, round(HZ * each) + 1)[1:]:
            sent.append(np.clip(now + (to - now) * s, -hands.ends, hands.ends))
            yield dict(zip(ARM, sent[-1]))
            at = read_arm(hands.bus)
            if np.abs(np.array(sent) - at).max(1).min() > PUSHING:
                yield dict(zip(ARM, at))
                raise Bumped("policy: the arm ran into something, and holds there")
        now = to


def corner(still, moved, hand):
    """The two fingertips in a picture, and a third point that makes a right angle with them, on the hand's side."""
    still, moved, hand = np.array([still, moved, hand], float)
    side = (moved - still)[::-1] * [-1, 1]
    return np.float32([still, moved, still + side * np.sign(side @ (hand - still))])


def mirrored(q):
    """The same pose in a mirror along the arm's middle (rad). The wrist's zero is 2.8 deg off that."""
    return q * [-1, 1, 1, 1, -1, 1] + [0, 0, 0, 0, .0974, 0]


class Policy:
    fingers = True  # it needs to know where they are in the wrist's picture
    knows = """sentences like "put red cube on blue pad", or two or three of them: "put red cube on blue pad then green cube on red
                         pad". Cubes and pads can be red, green, blue, yellow, purple or orange. Returns the step it says it is on:
                         "nothing" when it takes the job for done"""

    def __init__(self, file, hands, look, wrist):
        """look() and wrist() take the pictures of the desk and from the wrist (BGR)."""
        saved = torch.load(file, map_location="cpu", weights_only=False)
        self.net, self.stats = model.MiniPi(saved["config"]).eval(), saved["stats"]
        self.net.load_state_dict(saved["model"])
        self.hands, self.look, self.wrist = hands, look, wrist

    def show(self):
        """The wrist's picture with the jaws shut, and with them JAWS apart, for the agent to find FINGERS in."""
        self.hands.run(self.hands.clamp())
        shut = self.wrist()
        self.hands.run(self.hands.jaw(JAWS))
        return [shut, self.wrist()]

    def calibrate(self, eye, fingers):
        """eye: the camera on the desk. fingers: where FINGERS are in the wrist's picture."""
        kin = self.hands.kin
        front = own([460, 0, 480] - kin.origin, [195, 0, 0] - kin.origin, [0, 0, 1], 32.9, SMALL)
        desk = np.array([[x, y] for x in (60, 280) for y in (-160, 160)], float)
        seen = eye.pixel([[x, y, self.hands.high(x, y) + 10] for x, y in desk])  # right for things 1 cm up, near enough for the rest
        self.desk = cv2.getPerspectiveTransform(seen.astype(np.float32), front.pixel(np.c_[desk, np.full(4, 10)]).astype(np.float32))
        self.tips = cv2.getAffineTransform(corner(*fingers), corner(*own([4, -75, -30], [4, 0, -105], [0, -1, 0], 80, WRIST).pixel(FINGERS)))
        self.mirror = np.linalg.det(self.tips[:, :2]) < 0

    def pictures(self):
        """What it gets to see: the desk, and from the wrist."""
        out = []
        for im, how, size in ((self.look(), self.desk, SMALL), (self.wrist(), np.r_[self.tips, [[0, 0, 1]]], WRIST)):
            big = cv2.warpPerspective(im, np.diag([4, 4, 1.]) @ how, (4 * size[0], 4 * size[1]), borderMode=cv2.BORDER_REPLICATE)
            out.append(cv2.resize(big, size, interpolation=cv2.INTER_AREA))
        if self.mirror:
            out[0] = out[0][:, ::-1]
        return out

    def plan(self, ask):
        """The next 16 goals, a tenth of a second each (deg, the jaws' in mm), and what it says it is doing."""
        grip, offsets = self.hands.grip, self.hands.kin.offsets
        q = np.radians(np.r_[read_arm(self.hands.bus) + offsets, 0])
        q[5] = (gap(grip.read("Present_Position"), grip.cal) - 14.5) / 73
        pictures = [torch.tensor(im[..., ::-1].copy())[None] for im in self.pictures()]
        ask, q = torch.tensor([data.say(ask, data.ASK)]), torch.tensor((mirrored(q) if self.mirror else q)[None], dtype=torch.float32)
        step = self.net.say(pictures[0], ask, pictures[1], q)
        goals = data.decode(self.net.act(*pictures, q, ask, step), q, self.stats)[0].numpy()
        goals = mirrored(goals) if self.mirror else goals
        return np.c_[np.degrees(goals[:, :5]) - offsets, 14.5 + 73 * goals[:, 5]], data.words(step[0])

    def do(self, ask, say=print):
        """A skill for Hands: does what it is asked, one cube after another. Returns the last thing it said it was doing: "nothing"
        once it takes the job for done."""
        hands, step = self.hands, ""
        if strange := [w for w in ask.split() if w not in data.ID]:
            raise Refused(f"policy: it has never heard {', '.join(dict.fromkeys(strange))}")
        if hands.holding():
            raise Refused("it is holding something: put that down first")
        yield from hands.go(READY - hands.kin.offsets)
        yield from hands.jaw(40)
        sent = deque(maxlen=HZ // 5)
        for _ in range(round(LONGEST * (1 + ask.split().count("then")) / .8)):
            goals, new = self.plan(ask)
            if new != step:
                say(f"policy: {new}")
            step = new
            if step == "nothing":
                break
            yield from follow(hands, goals[:8], .1, 18, FASTEST, sent)  # then it looks again
        hands.extra = np.zeros(5)
        if hands.grip.closed:
            yield from hands.jaw(40)
            hands.held = None
        return step
