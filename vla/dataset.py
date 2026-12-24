"""Makes a LeRobot dataset of what demo() recorded, for training something else:   uv run --project vla vla/dataset.py put_the_eraser_on_the_note

lerobot-train takes it from there, for π0.5 on a rented card for example. train.py doesn't need this.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from demo import CAMERAS, FPS, SIZE

HERE = Path(__file__).parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def film(file):
    """Its pictures, RGB."""
    cap = cv2.VideoCapture(str(file))
    while (got := cap.read())[0]:
        yield cv2.cvtColor(got[1], cv2.COLOR_BGR2RGB)


def main(name):
    numbers, to = dict(dtype="float32", shape=(6,), names=JOINTS), HERE / "datasets" / name
    shutil.rmtree(to, ignore_errors=True)
    data = LeRobotDataset.create(f"so101/{name}", FPS, root=to, robot_type="so101", features={
        "observation.state": numbers, "action": numbers,
        **{f"observation.images.{c}": dict(dtype="video", shape=(SIZE[1], SIZE[0], 3), names=["height", "width", "channels"]) for c in CAMERAS}},
        streaming_encoding=True, encoder_drop_on_full=False)
    for one in sorted((HERE / "recordings" / name).iterdir()):
        if not (one / "ask.json").exists():  # it was cut off, or went wrong
            continue
        ask, rows = json.loads((one / "ask.json").read_text()), np.load(one / "arm.npy").astype(np.float32)
        for (state, action), *pictures in zip(rows, *[film(one / f"{c}.mp4") for c in CAMERAS], strict=True):
            data.add_frame({"observation.state": state, "action": action, "task": ask, **{f"observation.images.{c}": p for c, p in zip(CAMERAS, pictures)}})
        data.save_episode()
    data.finalize()
    print(f"{data.num_episodes} recordings, {data.num_frames / FPS / 60:.0f} minutes, in {to}")


if __name__ == "__main__":
    main(sys.argv[1])
