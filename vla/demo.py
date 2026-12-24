"""Records the arm as it does a job, for a model to learn it from: demo(ask) in a program for ../agent/server.py. 25 times a second
it keeps what both cameras see, where the joints are and what they are told. train.py learns from that.
"""
import json
import queue
import re
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path += [str(HERE.parent), str(HERE.parent / "agent")]

from arm import read_arm  # noqa: E402
from hands import gap  # noqa: E402

FPS, SIZE = 25, (640, 360)
START = 40  # mm between the fingertips when a job begins. What was left from the last one would say something about this one
SHUT = -20  # mm: what the jaws are told when they clamp. A model that says less than -10 means that too
CAMERAS = "camera1", "camera2"  # SmolVLA's names: the one that looks at the desk, and the one on the wrist


def state(hands):
    """Where the arm is: 5 angles (deg) and the jaws' opening (mm)."""
    return np.r_[read_arm(hands.bus), gap(hands.grip.read("Present_Position"), hands.grip.cal)]


def goal(hands):
    """What it has been told, the same way."""
    return np.r_[read_arm(hands.bus, "Goal_Position"), SHUT if hands.grip.closed else gap(hands.grip.read("Goal_Position"), hands.grip.cal)]


class Demo:
    """with demo("put the eraser on the note"): pick(...); place(...)"""

    def __init__(self, hands, views, ask, root=HERE / "recordings", name=None, fresh=True):
        """views(): what the two cameras see now (BGR). name: the folder to keep it in, for examples of several jobs together.
        fresh: whether it begins with the jaws open, as a job does. Or it begins just as the arm is, after a miss for example."""
        self.hands, self.views, self.ask, self.fresh = hands, views, ask, fresh
        folder = root / (name or re.sub(r"\W+", "_", ask.lower()).strip("_"))
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder / f"{max([int(f.name) for f in folder.iterdir() if f.name.isdigit()], default=0) + 1:03d}"

    def __enter__(self):
        if self.fresh:
            self.hands.run(self.hands.jaw(START))
        self.folder.mkdir()
        self.rows, self.due, self.todo = [], 0, queue.Queue()
        self.writer = threading.Thread(target=self.write)
        self.writer.start()
        self.hands.tape = self.tick
        return self

    def tick(self):
        now = self.hands.clock.perf_counter()
        if now >= self.due:
            self.due = max(self.due + 1 / FPS, now)
            self.todo.put(self.views())
            self.rows.append([state(self.hands), goal(self.hands)])

    def write(self):
        films = [cv2.VideoWriter(str(self.folder / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE) for name in CAMERAS]
        while pictures := self.todo.get():
            for film, im in zip(films, pictures):
                film.write(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA))
        for film in films:
            film.release()

    def __exit__(self, wrong, *_):
        """It ends with the arm folded away: that is how a model learns to say that it is done."""
        try:
            if not wrong:
                self.hands.run(self.hands.park())
        except BaseException:
            wrong = True
            raise
        finally:
            self.hands.tape = None
            self.todo.put(None)
            self.writer.join()
            np.save(self.folder / "arm.npy", np.array(self.rows))
            (self.folder / "ask.json").write_text(json.dumps(self.ask))
            if wrong:
                self.forget()

    def forget(self):
        """For when it went wrong: a model would copy that too. It is kept, but train.py passes it by."""
        if (self.folder / "ask.json").exists():
            (self.folder / "ask.json").rename(self.folder / "failed.json")
