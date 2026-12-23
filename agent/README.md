# Claude on the arm

Tell Claude Code what you want done on the desk, and it does it with the SO-101. It looks through a camera, writes a short
program of moves, runs it, and checks the next picture. People call this a robot-use agent.

![Claude finds the battery for a dead remote](film.gif)

## Try it

Nothing has to be plugged in. This starts a simulated arm at a desk with things on it:

```
uv run agent/server.py
```

The arm is on http://localhost:8011. In a second terminal, in this folder:

```
claude --mcp-config agent/mcp.json
```

Then ask for something, like `tidy the desk up a bit`. `--task stack --seed 4` starts at another desk, and `tasks.py` has
them all.

## How it works

1. Claude gets a picture of the desk, 1280 by 720.
2. It says where things are in pixels, and puts a few moves in a Python program: `pick`, `place`, `push`, and `look` for a
   new picture.
3. `eyes.py` turns the pixels into places on the desk, and `hands.py` moves the arm there. It comes down slowly and stops
   when it lands on something. Afterwards it says how wide the thing between its fingers is, or that there is nothing.
4. The arm folds itself away, and Claude gets a new picture to check.

Claude never sends joint angles, and it gets no help with what it sees. The code does the geometry, and Claude decides.

It writes programs because that did better on real robots: with the same model, 89 points out of 100 against 57.5 for one
move at a time ([Robocurve](https://robocurve.org/)). Part of that gap may be time, since the one-move runs were cut off
sooner.

Claude Code is the brain, and it gets the arm over MCP, the usual way to hand an agent tools. So it runs on a normal Claude
plan, without an API key.

## How well it does

Nine tasks at two desks each, in simulation. Whether a task worked is up to the simulator. Claude's own opinion doesn't
count.

| | Done | Typical time | Would cost on the API |
|---|---|---|---|
| Opus 5.6 | 18 of 18 | 23 s | $0.07 |
| Sonnet 5.6 | 18 of 18 | 18 s | $0.03 |
| Haiku 5.5 | 11 of 18 | 26 s | under a cent |
| Opus 5.6, through a laptop's own webcam | 18 of 18 | 29 s | $0.10 |
| Sonnet 5.6, through a laptop's own webcam | 18 of 18 | 36 s | $0.07 |

The arm was simulated without waiting for it. On a real one, add about 40 s of moving. The tasks go from putting a cube on
a pad to stacking three, swapping two, and working out which thing a dead remote needs. `exam.py` runs them again.

The simulated arm is wrong in the ways yours is: joint zeros a degree off, gears that stick, servos that sag. The desk is
too clean, though. Real things are shiny, soft, or in each other's way, so expect less. The closest thing I found on a real
SO-101 is [29 of 40 cubes](https://github.com/Yufeng1216/Lerobot_so101/blob/HEAD/docs/09_zero_shot_vlm.md), with Haiku 5.5
and one move at a time.

## With a small model under it

The mini π1 in [`pi/`](../pi/README.md) moves the arm by itself, from pictures. Claude can hand it jobs:

```
uv run agent/server.py --task sort --policy pi/runs/final-varied/model.pt
```

Now a program can also call `policy("put red cube on red pad then blue cube on blue pad")`. The small model works out every
move, ten a second, on the laptop's processor. Claude reads the desk, picks the sentences, and looks whether it worked.

For cubes on pads `pick` and `place` are still better. A learned model earns its place on what is hard to write down, like
a cloth or a cable, once it has seen that done. On a real SO-101, SmolVLA finished 46% of its tries alone and 71% with an
agent over it ([EmbodiedRSI](https://arxiv.org/abs/2610.10498)).

This only works in simulation so far. The small model also looks through a camera on the wrist, and your arm has none yet.

## On the real arm

**None of this has moved the real arm yet.** What talks to the servos ran against LeRobot's own code with simulated servos
at the other end of the wire.

You need a webcam that looks at the desk from the front: about 45 cm out from the arm's base, 50 cm up, facing the arm. A
$20 one on a stand will do. The laptop's own camera works too if the laptop faces the arm. In simulation the arm then lands
about 3 mm off, against under 1 mm.

Windows can crop a webcam's picture to follow your face. Turn that off, in Settings, Bluetooth & devices, Cameras: a crop
that moves spoils the calibration, and nothing would tell you.

1. Clear the desk, put the arm in its rest pose, and stop `keys.py`.
2. `uv run agent/server.py --real --camera 1`. Camera 0 is usually the laptop's own.
3. Start Claude as above and say `calibrate the camera`. The arm shows its fingertip in 14 places, touching the desk in
   eight of them, and Claude says where it sees it. It takes a minute or two, and once is enough until the camera moves.
4. Put a block or a pen on the desk and ask for it.

Before every move the page shows what Claude is aiming at, and waits for you to press **Let it move**. When you trust it,
start it with `--no-ask`.

**To stop it:** the red button on the page, any of F1 to F6, Esc in Claude Code, or Ctrl+C in the server's window. The arm
holds where it is. `uv run keys.py --release` lets it go.

What it can't do:

- Things wider than 5 cm, taller than about 7 cm, or outside 9 to 26 cm from its base.
- See what is in its way. It carries things 8 cm above the desk and stops when it runs into something, after hitting it
  with 2 or 3 kg. Clear away anything tall or fragile.
- Anything that needs feeling around: plugs, zips, screw caps. The best agents fail at those too.

Claude sees whatever the camera sees, so mind what is on the desk.

## Keeping a program

A program can find things itself, with `look()` and OpenCV. Then it doesn't need Claude any more. Ask for one that works
wherever the things lie, let Claude try it a few times, and have it saved in `programs/`. It wrote this one in six minutes:

```
uv run agent/server.py --task sort --seed 7 --program agent/programs/sort.py
```

It sorted the cubes at 40 desks out of 40 that it had never seen, in about 46 s of moving each.

## What's in here

- `server.py` is what you start: the tools Claude gets, and the page.
- `hands.py` has the moves, and `eyes.py` the camera's maths and calibration.
- `policy.py` runs the small model.
- `table.py` is the simulated desk, `tasks.py` what to ask for at it, and `exam.py` counts how often that works.
- `programs/` has what is worth keeping, and `logs/` every picture and program, on this PC only.
