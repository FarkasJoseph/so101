"""Lets a model that LeRobot trained drive the arm: SmolVLA, ACT, or another one that takes pictures and says a run of goals.
../agent/server.py --policy uses it, when that is a folder.
"""
import json
from collections import deque

import cv2
import numpy as np
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from demo import CAMERAS, FPS, SIZE, START, state
from hands import PARK, Refused
from policy import follow
from skills import HZ

LONGEST = 40  # s for one job
FASTEST = 100  # deg/s. The arm's own examples stay under 65


class Policy:
    fingers = False  # it doesn't need to know where they are in the wrist's picture
    steps = 25  # of the goals it says, before it looks again: a second

    def __init__(self, folder, hands, now):
        """folder: one of runs/. now(): what the two cameras see (BGR)."""
        self.knows = " and ".join(f'"{ask}"' for ask in json.loads((folder / "asks.json").read_text()))
        config = PreTrainedConfig.from_pretrained(folder)
        config.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = get_policy_class(config.type).from_pretrained(folder, config=config).eval()
        self.before, self.after = make_pre_post_processors(config, folder, preprocessor_overrides={"device_processor": {"device": config.device}})
        self.hands, self.now = hands, now

    def plan(self, ask):
        """The goals from now on, 25 a second (deg, the jaws' in mm)."""
        pictures = self.now()  # in the same order as in a recording: first these, then the joints
        see = {"observation.state": torch.tensor(state(self.hands), dtype=torch.float32), "task": ask}
        for name, im in zip(CAMERAS, pictures):
            see[f"observation.images.{name}"] = torch.tensor(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)[..., ::-1].copy()).permute(2, 0, 1) / 255
        with torch.inference_mode():
            return self.after(self.net.predict_action_chunk(self.before(see)))[0].float().cpu().numpy()

    def do(self, ask, say=print):
        """A skill for Hands. It is done when it has folded the arm away again, as it was at the end of every recording."""
        hands, sent, away, shut, had = self.hands, deque(maxlen=HZ // 5), False, False, False
        if hands.holding():
            raise Refused("it is holding something: put that down first")
        yield from hands.go(PARK)
        yield from hands.jaw(START)
        for _ in range(LONGEST * FPS // self.steps):
            goals = self.plan(ask)[:self.steps]
            yield from follow(hands, goals, 1 / FPS, -5, FASTEST, sent)  # -20 is shut, and after a miss the examples open the jaws to 8
            home, shut, had = np.abs(goals[-1][:5] - PARK).max() < 5, shut or goals[:, 5].min() < -5, had or hands.held
            if home and away and not hands.grip.closed:
                if had or not shut:
                    break
                away = False  # the jaws shut on nothing, and it came home as if it were done: once more
            away = away or not home
        else:
            say(f"policy: it hadn't finished after {LONGEST} s")
        hands.extra = np.zeros(5)
        if hands.grip.closed:
            yield from hands.jaw(START)
            hands.held = None
