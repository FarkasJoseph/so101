# so101

yo, this is my playground for an SO-101, a little 3D-printed robot arm with six servos. I'm trying stuff out in here, so
things will be half-finished, and some of it probably only works on my arm.

The biggest part is `agent/`: you type what you want done on the desk, and Claude does it with the arm.

The first thing it did was be my helping hands while I solder. `keys.py` puts what it can do on the F keys, and they work from any
window so I don't have to click around with an iron in my hand:

| Key | What the arm does |
|---|---|
| F1 | clamps the gripper really tight, or opens it about 5 mm. Not on nothing: that can wedge a finger in its socket |
| F2 | extends or retracts |
| F3 | same as F2 but 5 seconds later |
| F4 | goes straight down 3 inches, or back up |
| F6 | goes compliant, so I can push it around and it holds wherever I leave it |

## What's in here

- `skills/` has one file for each kind of thing the arm can do, so I can mix and match them later. `skills/__init__.py`
  says how to add one.
- `keys.py` is the F keys (Windows only). `keys.cmd` starts it with a double-click (put your `--id` on its last line
  first).
- `bringup.py` checks the whole arm, from the USB port to moving every joint.
- `calibrate.py` works out how far off the joint zeros are from touching the corners of a sheet of paper. My first try was
  still off by about 7 mm, so this one needs work.
- `goto.py` sends the tip of the gripper to an x, y, z you type in.
- `arm.py` and `kinematics.py` are what the rest is built on: talking to the servos, and the math for where the tip is.
- `labs/` is one 15 to 20 minute thing to do with the arm for each lecture of ETH Zürich's Robot Learning course. There's a
  simulated arm to try them on first.
- `pi/` is a tiny copy of Physical Intelligence's π1, only in simulation for now. You type what you want and it does it.
- `agent/` puts Claude on the arm: you say what you want done on the desk, and it looks through a webcam and does it. On
  the real arm it has typed on my keyboard, put things where I asked for them, and learnt to handle some it had never seen.
- `vla/` lets the arm teach itself: it plays with what's on the desk and films it, and a small model learns from that on the
  laptop in half an hour. On the real arm it then did 17 of 18 jobs from the camera pictures alone.
- `NIGHT_SHIFT.md` is the log of what was built while I slept, and what only works in simulation.
- `model/` is TheRobotStudio's [SO-101 model](https://github.com/TheRobotStudio/SO-ARM100) for MuJoCo, under Apache 2.0.

## Running it

You need [uv](https://docs.astral.sh/uv/) and an arm already calibrated with LeRobot's `lerobot-calibrate`. Pass the name
you gave it there as `--id`.

```
uv run bringup.py --id your_arm
uv run keys.py --id your_arm
```

The other parts. These need no arm:

```
uv run --project vla agent/server.py --names --task one    # Claude on a simulated arm, at http://localhost:8020
uv run labs/lab01_engineer_and_pupil.py --sim              # a lab
```

[agent/README.md](agent/README.md) says how to start it on the real arm, and [vla/README.md](vla/README.md) how to teach the arm a
model of its own. [pi/README.md](pi/README.md) has to train its model first.

My servos are 12 V STS3215 clones and the gains in `arm.py` are set for those, so check them before running this on yours.
`keys.py` also loosens some of the gripper's limits so it can squeeze harder, and the other scripts won't run until one of
them is put back. To do that, stop it with Ctrl+C, hold the arm up because it all goes limp, and run
`uv run keys.py --id your_arm --release`.

The arm can't sense what's around it, so keep your hands clear when it moves. With `keys.py` running, any of its keys stops
a move.
