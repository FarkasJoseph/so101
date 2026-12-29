# so101

yo, this is my playground for an SO-101, a little 3D-printed robot arm with six servos. I'm trying stuff out in here, so
things will be half-finished, and some of it probably only works on my arm.

The main thing is the harness in `agent/`: I say what I want done on my desk, and Claude does it with the arm.

## The harness right now

<!-- .claude/hooks/readme.py holds back a push until this section is as new as the code. Say how things are now, count only what the
cameras showed, never what the arm says it did, and keep the table under nine rows by merging old ones. -->
*Updated 29 December 2026, 01:42*

One Claude Opus has the whole job, from the first thing I say until it's done. It looks through three webcams and thinks while the
arm is still moving, up to four moves ahead. The moves are plain code that feels its way and checks what came of it, and Opus picks
them, fixes them or writes new ones. It can play a plan through in a physics copy of the desk first. After a job it goes over what
went wrong, practises that in simulation and writes down what it learnt.

Every version gets the same test: dump the cup out, stand five dominoes up in a row, knock them over, and put everything back in the
cup with the eraser on top. The newest one took 6 min 20 s with nobody helping. The record is 5½ minutes and I want it under 5.
About 80 seconds of the last run went into looking for things, so that's next.

It has also turned a bottle over five times in a row, in 253 s the first time and 26 s the last. Its first wipe of the desk with the
eraser took 172 s. It practised by itself after that, and wiping the other way took 83 s.

What still goes wrong: its normal grip closes with full force and doesn't notice when something gives, which has cracked my plastic
cup. Things more than about 40 cm away are out of reach, nothing works that has to fit within 5 mm, and cloth is hopeless.

### How it got here

| When | What was new | How the test went |
|---|---|---|
| 26 Dec | Three layers: code for what it knows, Haiku for my words, Opus only for what's new. Long programs with fixed steps | 7 tries, never got through. One step failed and the rest was useless |
| 27 Dec, 2 am | Four Opus taking turns, so that one is always looking | Worse. None had seen what the others saw |
| 27 Dec, noon | One Opus that remembers the whole job and picks one short move after another | 10 to 11 min, the first time it got through |
| 27 Dec, afternoon | It plans whole stretches, like "until no domino is left lying" | 5½ to 10 min |
| 27 Dec, night | It tries things in a physics copy of the desk first | 6½ and 8½ min |
| 28 Dec | It says how things should end up, and code finds the way there. After each job it fixes its own moves | 10 to 20 min, one that got stuck, and the cracked cup |
| Night to 29 Dec | It finds the clear cup by what stands out against the empty desk. The cameras don't slow its maths down any more | 7 and 11½ min, one stopped, then 6⅓ min |

[agent/README.md](agent/README.md) says how it works, [agent/ARCHITECTURE.md](agent/ARCHITECTURE.md) why it's built like that, and
[NIGHT_SHIFT.md](NIGHT_SHIFT.md) is the long log of what was built while I slept.

## What else is in here

- `keys.py` makes the arm my [helping hands](#helping-hands) while I solder. `skills/` has one file for each kind of thing it can
  do there, and `skills/__init__.py` says how to add one.
- `bringup.py` checks the whole arm, from the USB port to moving every joint, and `goto.py` sends the tip of the gripper to an x, y, z
  you type in.
- `calibrate.py` works out how far off the joint zeros are from touching the corners of a sheet of paper. My first try was
  still off by about 7 mm, so this one needs work.
- `arm.py` and `kinematics.py` are what the rest is built on: talking to the servos, and the math for where the tip is.
- `vla/` has small models that move the arm from camera pictures. One learnt from films of the arm playing with what's on the desk,
  and then did 17 of 18 jobs on the real arm. Another learnt in simulation, and does the last seconds of a grip for the harness.
- `pi/` is a tiny copy of Physical Intelligence's π1, only in simulation. You type what you want and it does it.
- `labs/` is one 15 to 20 minute thing to do with the arm for each lecture of ETH Zürich's Robot Learning course.
- `model/` is TheRobotStudio's [SO-101 model](https://github.com/TheRobotStudio/SO-ARM100) for MuJoCo, under Apache 2.0.

## Running it

You need [uv](https://docs.astral.sh/uv/) and an arm already calibrated with LeRobot's `lerobot-calibrate`. Pass the name
you gave it there as `--id`.

```
uv run bringup.py --id your_arm
```

The harness also needs an Nvidia card, and only runs on a real arm with real webcams so far.
[agent/README.md](agent/README.md#on-the-real-arm) says how to start it. These need no arm at all:

```
uv run labs/lab01_engineer_and_pupil.py --sim      # a lab
uv run agent/server.py                             # Claude Code on a simulated arm, without the harness: see agent/MORE.md
```

My servos are 12 V STS3215 clones and the gains in `arm.py` are set for those, so check them before running this on yours.
The arm mostly doesn't notice what's in its way, so keep your hands clear when it moves.

## Helping hands

The first thing the arm did was be my helping hands while I solder. `uv run keys.py --id your_arm` puts what it can do on the F keys
(Windows only), and they work from any window so I don't have to click around with an iron in my hand. `keys.cmd` starts it with a
double-click (put your `--id` on its last line first).

| Key | What the arm does |
|---|---|
| F1 | clamps the gripper really tight, or opens it about 5 mm. Not on nothing: that can wedge a finger in its socket |
| F2 | extends or retracts |
| F3 | same as F2 but 5 seconds later |
| F4 | goes straight down 3 inches, or back up |
| F6 | goes compliant, so I can push it around and it holds wherever I leave it |

Any of these keys stops a move. `keys.py` also loosens some of the gripper's limits so it can squeeze harder, and the other
scripts won't run until one of them is put back. To do that, stop it with Ctrl+C, hold the arm up because it all goes limp, and run
`uv run keys.py --id your_arm --release`.
