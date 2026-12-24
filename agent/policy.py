"""A small trained model that moves the arm by itself, so that the agent can hand it a job: pi/'s mini pi1. It gets a sentence
and two small pictures, one of the desk and one from the wrist, and says what the arm should do for the next 1.6 seconds, over
and over. It runs on the processor, in a fifth of a second.

It learned with its own camera, in one place. The agent's camera can be anywhere, so its picture is redrawn as that one would
have seen the desk.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from arm import ARM, read_arm
from eyes import Eye
from hands import Refused, gap, steps
from skills import HZ

sys.path.append(str(Path(__file__).parents[1] / "pi"))
import data  # noqa: E402
import model  # noqa: E402

READY = np.array([0, -28, 32, 86, 3.])  # deg in the model's angles: where the arm was when it learned to begin
SMALL = (128, 96)  # its picture of the desk. The one from the wrist is 64 x 64
LONGEST = 12  # s for each thing on the list


def own_eye(kin):
    """The camera it learned with, as an Eye (pi/world.py's `front`)."""
    at, to = np.array([460, 0, 480]) - kin.origin, np.array([195, 0, 0]) - kin.origin
    z = (to - at) / np.linalg.norm(to - at)
    x = np.cross(z, [0, 0, 1]) / np.linalg.norm(np.cross(z, [0, 0, 1]))
    return Eye([*Rotation.from_matrix(np.c_[x, np.cross(z, x), z]).as_rotvec(), *at, np.log(SMALL[1] / 2 / np.tan(np.radians(32.9 / 2)))], [0, 0, 0], SMALL)


class Policy:
    def __init__(self, file, hands, eye, look, wrist):
        """look() and wrist() take the pictures (BGR), the first one through eye."""
        saved = torch.load(file, map_location="cpu", weights_only=False)
        self.net, self.stats = model.MiniPi(saved["config"]).eval(), saved["stats"]
        self.net.load_state_dict(saved["model"])
        self.hands, self.look, self.wrist, own = hands, look, wrist, own_eye(hands.kin)
        desk = np.array([[x, y] for x in (60, 280) for y in (-160, 160)], float)
        seen = eye.pixel([[x, y, hands.high(x, y) + 10] for x, y in desk])  # right for things 1 cm up, near enough for the rest
        self.redraw = cv2.getPerspectiveTransform(seen.astype(np.float32), own.pixel(np.c_[desk, np.full(4, 10)]).astype(np.float32))

    def plan(self, ask):
        """The next 16 goals, a tenth of a second each (deg, the jaws' in rad), and what it says it is doing."""
        grip, offsets = self.hands.grip, self.hands.kin.offsets
        q = np.radians(np.r_[read_arm(self.hands.bus) + offsets, 0])
        q[5] = (gap(grip.read("Present_Position"), grip.cal) - 14.5) / 73
        big = cv2.warpPerspective(self.look(), np.diag([4, 4, 1.]) @ self.redraw, (4 * SMALL[0], 4 * SMALL[1]), borderMode=cv2.BORDER_REPLICATE)
        pictures = [torch.tensor(im[..., ::-1].copy())[None] for im in (cv2.resize(big, SMALL, interpolation=cv2.INTER_AREA), self.wrist())]
        ask, q = torch.tensor([data.say(ask, data.ASK)]), torch.tensor(q[None], dtype=torch.float32)
        step = self.net.say(pictures[0], ask, pictures[1], q)
        goals = data.decode(self.net.act(*pictures, q, ask, step), q, self.stats)[0].numpy()
        return np.c_[np.degrees(goals[:, :5]) - offsets, goals[:, 5]], data.words(step[0])

    def do(self, ask, say=print):
        """A skill for Hands: does what it is asked, one cube after another. Returns the last thing it said it was doing: "nothing"
        once it takes the job for done."""
        hands, grip, step = self.hands, self.hands.grip, ""
        if strange := [w for w in ask.split() if w not in data.ID]:
            raise Refused(f"policy: it has never heard {', '.join(dict.fromkeys(strange))}")
        if hands.holding():
            raise Refused("it is holding something: put that down first")
        yield from hands.go(READY - hands.kin.offsets)
        yield from hands.jaw(40)
        now = hands.at()
        for _ in range(round(LONGEST * (1 + ask.split().count("then")) / .8)):
            goals, new = self.plan(ask)
            if new != step:
                say(f"policy: {new}")
            step = new
            if step == "nothing":
                break
            for goal in goals[:8]:  # then it looks again
                if goal[5] < .05 and not grip.closed:
                    grip.toggle()  # a real clamp, which looks after its own heat
                elif goal[5] > .2:
                    grip.closed, grip.squeezed = False, None
                    grip.goal(steps(14.5 + 73 * goal[5], grip.cal))
                for s in np.linspace(0, 1, HZ // 10 + 1)[1:]:
                    yield dict(zip(ARM, np.clip(now + (goal[:5] - now) * s, -hands.ends, hands.ends)))
                now = goal[:5]
        hands.extra = np.zeros(5)
        if grip.closed:
            yield from hands.jaw(40)
        return step
