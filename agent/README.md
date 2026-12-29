# Claude on the arm

You say what you want done on the desk, and the SO-101 does it: `dump the cup out, stand the dominoes up in a row, knock them over and put it all back`. Nothing has
to be marked or taught first. If the arm has no move for something, Claude works one out.

![Claude finds the battery for a dead remote](film.gif)

*A simulated arm on one of its first days.* How good the real one is by now, and what was tried on the way, is on [the front page](../README.md#the-harness-right-now).

One mind, Claude Opus, has the whole job, from your first word until it is done:

| Part | What it does |
|---|---|
| **The mind** (`brain.py`) | Looks at the pictures of the last move while the arm is at the next one, plans up to four moves ahead, and breaks off what goes wrong. It can read each move, mend it, or write its own |
| **The moves** (`acts.py`, `moves/`) | Code. `hold(3)` takes thing number 3, and `put(3, 2)` lays it on number 2: that one finds the grips and the way by itself, looks after each step, and says what stands against it if there is none |
| **The eyes** (`sight.py`, `plain.py`) | Keep one numbered list of what lies on the desk, with places and sizes. Clear things are found by what stands out against the empty desk |
| **The imagination** (`twin.py`) | Four to twelve copies of the desk with physics in them, as many as there is memory for. The mind can try up to four programs there while the arm moves. It hears what tips over, how hard a finger presses, and whether it still works with everything a few mm off |
| **The helpers** (`--helpers 2`) | More minds that can't move the arm. Each gets one difficult step and tries dozens of ways in the copies, while the arm is at something else: [SWARM.md](SWARM.md) |
| **The reflex** (`vla/touch.py`) | A small network for the last seconds of a grip or a set-down. It looks five times a second. Without it, the moves do that part in plain code |
| **Practice** (`learn.py`) | After a job it mends the move that was to blame, or writes down a new one, and tries that on up to 24 imagined desks before it is kept |
| **The notebook** (`notebook.txt`) | Up to 100 lines on what it has found out about this arm. It reads them when it wakes up |

Why it is built like this is in [ARCHITECTURE.md](ARCHITECTURE.md).

## What you can say

Say it in your own words. These are from the real arm:

| Say | How it went |
|---|---|
| `wipe the desk in front of you with the eraser, from side to side`, and then `again, but top down this time` | 172 s, and then 83 s |
| `move the bottle five inches left and place it upside down` | It fell four times. With the imagination it stood at the first try, after 196 s |
| `one domino lies beside your base. Bring it to the middle of the desk and stand it up there` | Nine misses. After five minutes of practice in simulation it took 143 s |
| `tip the cup over gently, then stand it up again` | 55 s |
| `take the eraser and one domino out of the cup. Use the eraser to push the domino as far away as possible` | 160 s. It couldn't pull it back in |

In simulation it also built a bridge out of two dominoes and the eraser (161 s) and swapped the cup and the eraser (108 s), both the first time it was asked. It hid a cube under the cup in one of three tries, and laid the eraser
across the cup as a lid in one of two.

You can go on talking while it moves: `no, the other one` changes what it is doing.

**To stop it,** press the red button on the page or type `stop` there, or press F1, F2, F3, F4 or F6 in any window. It holds where it is, with what it carries, and does nothing
more until you say what. If the jaws have hold of a finger, pull the arm's 12 V plug, with a hand under the arm.

## Without an arm

The whole harness also runs at a simulated desk, with the same three cameras and at the real arm's speed. It needs no graphics card, only Claude Code with you logged in. One terminal for each:

```
uv run --project vla agent/simulated.py loose --seed 26 --page
uv run agent/live.py --high "" --low ""
uv run --project vla agent/brain.py "Stand all the dominoes up in a row."
```

http://localhost:8020 shows it at work, and the empty quotes keep the page off your webcams. `loose`, `full`, `tipped`, `upside` and `strange` are other desks, and another `--seed` puts the things elsewhere.
The first terminal prints how things really are, whatever the brain believes. The one thing that isn't as on the real desk: what lies where in a picture it hears from the simulator, and not from a network.

## On the real arm

**Keep your hands away while it moves.** It only looks out for hands while it folds itself away and while the reflex has the hand. In all other moves it doesn't.
Claude sees whatever the cameras see, so mind what is on the desk.

You need [uv](https://docs.astral.sh/uv/), Claude Code with you logged in (no API key), an Nvidia card with 3 GB to spare, and webcams: one that looks at the desk from the front, about 45 cm out
from the arm's base, 50 cm up and facing the arm, and one on the wrist. A third one low at the side shows how far a standing thing leans. Turn off what crops a webcam's picture to follow
your face (in Windows: Settings, Bluetooth & devices, Cameras). A crop that moves spoils the calibration, and nothing would tell you.

1. Clear away what is tall or fragile. Stop `keys.py`, let go with `uv run keys.py --release`, and put the arm in its rest pose. Do the same before you start this a second time,
   or the server can't connect to the arm.
2. Start it. `--camera`, `--wrist` and `--side` take a part of each webcam's name in Windows, and a wrong one makes it list them all. If your arm isn't called `makecu` in LeRobot, add
   its name with `--id`.

   ```
   uv run --project vla agent/server.py --real --names --alone --no-ask --pace 1.5 --camera USB --wrist Innomaker --side LifeCam
   ```

   If you sit at the arm's left, add `--left 42`: its base won't turn further towards you than that. If you have trained [the reflex](../vla/README.md#the-seconds-of-contact), add
   `--policy` and its folder in `vla/runs/`.
3. The first time, each camera's place has to be measured. For the one over the desk, start `claude --mcp-config agent/mcp.json` in a second terminal and ask it to
   `calibrate the camera`: the arm shows its fingertip in 16 places, and Claude says where it sees it. For the other two, `calibration/wrist.json` and `side.json`, nothing here can do that yet.
   After that the arm notices by itself when it or the camera over the desk has been moved a little, and puts that right.
4. Open http://localhost:8020 and say what you want. The first order wakes the mind, which takes some seconds, and it stays awake for the next ones.

`--alone` lets it go on by itself after it has run into something, up to three times in a row. Without `--no-ask` it waits for a green button before each move, which is a good way to begin.

Two files say what stands around your desk. In `calibration/desk.txt` you write that in your own words, for the mind. `calibration/around.json` says how far out the arm may go which way,
as `[[deg, mm], ...]`.

No printed arm is quite like its drawing. With the wrist turned by 90 degrees my arm's hand hangs askew by nearly 4, so its fingertips were 6 mm from where it thought, and it missed 14 of 25
grips like that. `wrist_axis` in the arm's calibration says how the hand really turns. As it works, the server compares what two cameras see of the desk's grain, and prints how far off a turned
hand is.

## What it can't do

- Be trusted with thin things yet. Its full squeeze has broken two plastic cups. Since 29 December the jaws feel what they don't know as they close, stop as soon as it gives way, and hold gently what is known to be soft. In simulation
  they stop on a cup's wall at 7 N, where the grip that cracked the first cup had 24. The real gripper hasn't been tested with it.
- Take things that are much wider than 5 cm where it grips them, because further open the jaws aren't parallel and squeeze them out. Nor what lies further out than about 40 cm.
- Anything that has to fit with less than 5 mm to spare, like plugs, zips and keys.
- Cloth, and whatever else has no clear outline.
- Hold something with one hand and work on it with the other.

## The page

http://localhost:8020 shows the pictures on the left, with what the arm does and why, and what comes next. In the middle are the copies of the desk in which Opus and its helpers try things out:
little scenes that move while they are worked out, with what is tried, whose idea it is and how it ended. A click makes one large, and then the mouse turns it. If a helper tries one way with many
other numbers, all of these are see-through in one scene, green or red by how they went. On the right is what Opus thinks: what it saw, what it thought, what it decided and why, and what came of
it. Under the scenes is the last minute: what you said, each thought and each move, so one sees that it thinks while the arm moves. Red is what failed, or what the mind broke off.

Whoever has the page can move the arm, so it only answers this computer. `uv run agent/phone.py` is the way in for a phone on the same wifi: it prints a link, and saves it as a QR picture in
`calibration/phone.png`. Only who has the link gets in: delete `calibration/phone.key` for a new one. It is plain http, so anyone who can read your wifi's traffic can read the link too.

`uv run agent/ears.py` lets you talk to it instead: hold F8 and say what you want. The sound stays on this PC.

## What it remembers

All of it stays on this PC, in files that you can read: `notebook.txt` is what the mind has found out, `moves/` how something is done, `things.json` how a thing looks and how large it is,
`desk.jsonl` what lay where and when, and `logs/` every job with all that was thought and done.

## How good is a move?

```
uv run agent/rate.py 'stand_up("domino")' --things "domino,eraser,clear plastic cup"
```

This runs it at random simulated desks, four at once, with no arm and no graphics card. It says how often it came out right, how long the arm takes, and what went wrong most often, with a
picture of each. It goes by where the simulator has everything and never by what the arm says. How far to trust that: `uv run agent/fidelity.py` has the simulated arm do again what the real one
did on 26 December 2026, and prints both side by side.

## What's in here

- `server.py` is the arm: all that a program can call. `hands.py` moves it, `glide.py` keeps it from stopping at every corner, and `watch.py` follows the desk while it does.
- `brain.py` is the mind, `twin.py` its imagination, and `learn.py` what it does after a job. `runs.py` writes each job down as text: [54 of them](runs/README.md), with all that it saw, planned and got wrong.
- `acts.py` has the short moves, `plan.py` works out how `put()` gets a thing where you want it, and `moves/` is what the arm has worked out or been shown.
- `sight.py` and `names.py` find things by words and work out how to take them, `plain.py` finds clear ones, and `record.py` is the numbered list. `memory.py` keeps things and the diary.
- `cam.py` runs each webcam, `eyes.py` has the cameras' maths, and `grain.py` puts a camera right that has been moved.
- `live.py` is the page and `page/` what that is made of, `phone.py` and `phone.html` the one for a phone, `tell.py` goes between them and the server, `dreams.py` between them and the copies of the desk, and `ears.py` listens.
- `table.py` is the simulated desk and `pretend.py` its cameras and outlines. `simulated.py` puts the whole harness there, and `light.py` makes the arm's 3D files small enough for a dozen copies. `rate.py` and `truth.py` say how good a move is there, and `fidelity.py` and `real.json` hold it against the real arm.
- `typist.py`, `overlay.py`, `policy.py`, `exam.py`, `tasks.py` and `programs/` belong to [other ways to use it](MORE.md): Claude Code itself on a simulated arm or the real one, showing
  it a move by hand, having it type on your keyboard.
- `quick.py` and `practice.py` are from before 27 December: the pair of Haiku and Opus, and a way to have one move practise by hand. The arm no longer uses them.
