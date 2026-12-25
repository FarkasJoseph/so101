# Claude on the arm

Tell Claude Code what you want done on the desk, and it does it with the SO-101. It looks through a camera, writes a short
program of moves, runs it, and checks the next picture. People call this a robot-use agent.

![Claude finds the battery for a dead remote](film.gif)

## Try it

Nothing has to be plugged in. This starts a simulated arm at a desk with things on it:

```
uv run agent/server.py
```

The arm is on http://localhost:8020, and that page has a link to the desk. In a second terminal, in this folder:

```
claude --mcp-config agent/mcp.json
```

Each time you start the server again, start this again too: Claude only asks once what the arm can do.

Claude Code asks whether you trust this folder. In auto mode that's all it asks. Otherwise it also asks before it first uses each
of the arm's tools. Then tell it what you want, like `tidy the desk up a bit`. `--task stack --seed 4` starts at another desk,
and `tasks.py` has them all.

## How it works

1. Claude gets a picture of the desk, 1280 by 720.
2. It says where things are in pixels, and puts a few moves in a Python program: `pick`, `place`, `push`, and `look` for a
   new picture.
3. `eyes.py` turns the pixels into places on the desk, and `hands.py` moves the arm there. It comes down slowly and stops
   when it lands on something. Afterwards it says how wide the thing between its fingers is, or that there is nothing.
4. The arm folds itself away, and Claude gets a new picture to check.

Claude needs some seconds to think, and by then a picture can be old. So before a program starts, plain code compares the desk with the
last picture Claude got. If something has moved, the arm stays where it is and Claude gets the new picture. On the real arm Claude can also
wait for that: ask for `when I put the pen down, bring it to the note`. While the arm moves by name (`--names`), `watch.py` watches the desk with
every picture of the camera: when a hand reaches in, or what the arm is going for isn't where it lay, the arm stops, looks again and goes on
from there.

Claude never sends joint angles, and it gets no help with what it sees. The code does the geometry, and Claude decides.

It writes programs because that did better on real robots: with the same model, 89 points out of 100 against 57.5 for one
move at a time ([Robocurve](https://robocurve.org/)). Part of that gap may be the limits: the one-move runs were stopped after
40 calls to the model, and the programs had 20 minutes and no such cap.

Claude Code is the brain, and it gets the arm over MCP, the usual way to hand an agent tools. So it runs on a normal Claude
plan, without an API key.

## How well it does

Nine tasks at two desks each, in simulation. Whether a task worked is up to the simulator. Claude's own opinion doesn't
count.

| | Done | Typical time | Would cost on the API |
|---|---|---|---|
| Opus 5.6 | 18 of 18 | 25 s | $0.07 |
| Sonnet 5.6 | 18 of 18 | 18 s | $0.03 |
| Haiku 5.5 | 11 of 18 | 26 s | under a cent |
| Opus 5.6, through a laptop's own webcam | 18 of 18 | 29 s | $0.10 |
| Sonnet 5.6, through a laptop's own webcam | 18 of 18 | 36 s | $0.07 |

The arm was simulated without waiting for it. On a real one, add about 40 s of moving. Claude ran at low effort here and had
only the arm's tools, so in your own terminal it may take longer. The tasks go from putting a cube on a pad to stacking three,
swapping two, and working out which thing a dead remote needs. `exam.py` runs them again.

The simulated arm is wrong in the ways yours is: joint zeros a degree off, gears that stick, servos that sag. The desk is
too clean, though. Real things are shiny, soft, or in each other's way, so expect less. The closest thing I found on a real
SO-101 is [29 of 40](https://github.com/Yufeng1216/Lerobot_so101/blob/HEAD/docs/09_zero_shot_vlm.md): a soft toy from five
marked spots into a box, with Haiku 5.5, one move at a time, a camera above the desk and one on the wrist.

## With a small model under it

The mini π1 in [`pi/`](../pi/README.md) moves the arm by itself, from pictures. Claude can hand it jobs:

```
uv run agent/server.py --task sort --policy pi/runs/final-varied/model.pt
```

(Train that model first, as [`pi/`](../pi/README.md) says: about two hours.) Now a program can also call
`policy("put red cube on red pad then blue cube on blue pad")`. The small model works out every move, ten a second, on the
laptop's processor. Claude reads the desk, picks the sentences, and looks whether it worked.

By itself the small model put one cube on its pad at 52 desks of 60. With Claude over it, and nothing but `policy()` to move the
arm, all three cubes were sorted at 9 desks of 10, typically in 54 s. At one of those Claude saw that a cube was off and sent
the small model back. At the tenth desk the model pushed a cube out of its own reach.

For cubes on pads `pick` and `place` are still better. A learned model earns its place on what is hard to write down, like
a cloth or a cable, once it has seen that done. On a real SO-101, SmolVLA finished 46% of its tries alone and 71% with an
agent over it, mostly because the agent understood the request better ([EmbodiedRSI](https://arxiv.org/abs/2610.10498)).

On the real arm it needs a second camera, on the wrist. I've only tried that in simulation so far:

```
uv run agent/server.py --real --camera USB --wrist Innomaker --policy pi/runs/final-varied/model.pt
```

`calibrate()` then also takes two pictures from the wrist, and Claude points out the fingers in them. That is all it needs to
turn and shift the picture until it looks like the one the model learned with, so there is nothing to train again. A camera on
the other side of the gripper works too: the arm is its own mirror image, so the model gets to see and to move everything
mirrored. With the camera on that other side it finished 119 of 158 simulated jobs of one cube each. It stops when the arm pushes against something.

Models that aren't made for cubes are in [`vla/`](../vla/README.md): the arm teaches them itself, on the real desk. `--policy` takes
those too.

## Show it a move

`pick`, `place` and `push` can't open a drawer. You can show Claude how, by hand and once:

```
uv run agent/server.py --task drawer
```

Ask it to `put the red cube in the drawer and close the drawer`. It takes hold of the handle and asks you, and the arm goes
soft. In simulation your mouse is the hand: drag the gripper by its arrows on the desk's page, then press **Done** on the arm's. On
the real arm you take the gripper and lead it.

What it keeps, in `moves/`, is how the handle went from where the arm had hold of it, and a note Claude writes for whoever does
it next. So the move also works for a drawer that stands elsewhere and opens another way. In my tests a simulated hand showed it
once, at one desk. After that a new Claude, with only the move and its note, got the whole job done at 13 other desks of 13 with
Opus 5.6, 10 of 10 with Sonnet 5.6, and 1 of 6 with Haiku 5.5. Without the move, Opus managed 0 of 5.

It repeats what you did, at 20 degrees a second, and doesn't feel its way. When it meets something it stops there and says how
far it got. The idea is from [RTGR](https://arxiv.org/abs/2612.20904), where a bigger arm learned three jobs like that, from one
showing each.

## Type an email

![The simulated arm types what Claude wrote](typing.gif)

```
uv run agent/server.py --task email
```

Ask it to `type an email to Sam that says I'm running ten minutes late`. Claude writes the email, and the arm types it with one
fingertip, at about 1.4 s a key. I had 24 simulated arms type a line of 64 characters, each arm wrong in its own way, and all 24
got it right.

**It works on my real arm and keyboard too.** On its first night it typed six texts, 205 characters, and every one was right in
the end. About 20 letters came out wrong or twice on the way, and it took them back itself. One text needed two goes, because I leaned
on Alt, and that stops it.

The first time, somebody has to show it the keyboard: they lead its fingertip onto `1`, `-`, `Z`, `/` and the space bar, and the
computer says which key went down. In simulation a simulated hand does that. The other 47 keys follow from those five. The
computer also hears every key the arm presses, so the arm notices a wrong or doubled letter and takes it back.

On your own keyboard it needs no camera. If there is one on the wrist, unplug it first: for some keys the wrist turns further than its
cable goes, so with `--wrist` it doesn't type.

1. Put the keyboard in front of the arm, where it would be if the arm were the one sitting at it, with 13 cm between the arm's
   base and the space bar. 10 to 16 worked in simulation.
2. Start it as [below](#on-the-real-arm), but with `uv run agent/server.py --real`.
3. Ask Claude for the email. The page tells you when to show it the five keys. Press each with the arm's tip, and hold it down
   for half a second.
4. For capitals and signs like `?` and `!` the page then asks for Sticky Keys: press Shift five times and say yes. Windows
   keeps Shift for the next key from then on, and the arm has only one finger. Wait until the page asks, because Windows
   switches it off again when you press Shift together with another key.
5. Click where the text should go and press the right arrow key, and it starts. The one on the laptop will do, so that your
   hand is out of the way.

You can also leave Claude out: when the arm is ready, its page has a box for a text of your own. Tick **the keyboard has moved** there
if it has to be shown the keys again.

Esc stops it, and so does nearly any other key you press yourself. It won't type on when another window comes to the front,
but it can't tell the tabs of one browser window apart, so stay in the one with your email. It doesn't send the email: that
is up to you.

## On the real arm

**Typing, picking and placing have run on the real arm.** On its second day it moved my eraser around by itself for an hour and a half, and
255 of 283 times that went well. It puts things down about 5 mm from where they should go, now and then 11. A small model that it taught itself with that
has run on it too, with Claude giving it the jobs ([`vla/`](../vla/README.md)). Pushing, stacking, the drawer and
the mini π1 have only moved a simulated arm, through the same code.

The real arm taught me six things the simulation didn't have:

- A motor that has stood still for a while only looks where it is ten times a second, so its next move starts blind and jumps a few
  degrees too far.
- Every joint lags a little. `labs/sim_arm.py` now does both, and `hands.py` allows for them when it decides whether the arm has run
  into something.
- In the air the arm's idea of where its tip is doesn't quite fit with the one on the desk: they are about a centimetre apart. So the
  camera is calibrated mostly on places where the arm touches the desk.
- Jaws that shut hard on nothing can wedge their finger into its socket. After about twenty times mine were stuck, and the finger had to be
  unscrewed. Now they only press lightly when there is nothing between them, and it says so when they don't open.
- Printed fingers bend when they squeeze. The jaws took my 22 mm eraser for 15 mm, so everything landed 7 mm to one side. `bend` in
  `calibration/eye.json` makes up for that. For another arm, have it pick up something you've measured: `bend` is how many mm it says too little.
- A cable on the wrist has an end. At −145 degrees my wrist camera's plug came out, so with `--wrist` the wrist stays between −110 and 40.

You need a webcam that looks at the desk from the front: about 45 cm out from the arm's base, 50 cm up, facing the arm. A
$20 one on a stand will do. The laptop's own camera works too if the laptop faces the arm. In simulation the arm then lands
about 3 mm off, against about 1 mm.

Windows can crop a webcam's picture to follow your face. Turn that off, in Settings, Bluetooth & devices, Cameras: a crop
that moves spoils the calibration, and nothing would tell you.

1. Clear the desk. Stop `keys.py`, let go with `uv run keys.py --release`, and put the arm in its rest pose. The same goes for
   starting this a second time: `--release` puts the gripper's limits back, or the arm won't open.
2. `uv run agent/server.py --real --camera USB`, or another part of what Windows calls your webcam. A wrong one makes it list them all.
3. Start Claude as above, say `calibrate the camera`, and press **Go on** on the page. The arm shows its fingertip in
   16 places, touching the desk in ten of them, and Claude says where it sees it. It takes two minutes, and once is enough
   until the camera moves.
4. Put a block or a pen on the desk and ask for it.

Before every move the page shows what Claude is aiming at, and waits for you to press the green button, **Let it pick** for
example. Only folding itself away it does without asking, unless it has just run into something. When you trust it, start it
with `--no-ask`.

**To stop it:** the red button on http://localhost:8020, F1, F2, F3, F4 or F6 (not F5) in any window, or Ctrl+C in the server's. The arm
holds where it is, with what it carries. If it was just picking something up, the jaws open. To go on, tell Claude to carry
on, and press **Go on** on the page when that shows up. Esc in Claude Code stops the arm too, but only in a program's first
two minutes: after that Claude Code lets it run on in the background.

If the jaws have hold of something they shouldn't, like a finger, pull the arm's 12 V plug with a hand under the arm.
Otherwise let it go with Ctrl+C in the server's window, then `uv run keys.py --release`.

What it can't do:

- Things wider than 6 cm, taller than about 7 cm, or outside 11 to 33 cm from its base. The 33 is from simulation.
- See what is in its way. It carries things 8 cm above the desk and stops when it runs into something, after hitting it
  with 2 or 3 kg. Clear away anything tall or fragile.
- Anything that needs feeling around: plugs, zips, screw caps. The best agents fail at those too.

Claude sees whatever the camera sees, so mind what is on the desk.

## The arm's page

`server.py` starts `live.py`, and that is the page on http://localhost:8020. It shows the desk, with what the arm sees and what it aims
at drawn in, every step of the program that runs, and the red Stop button. When the arm needs something from you, the page says what,
with a button if there is something to press. A green one makes the arm move right away.

With `uv run --project vla agent/server.py --names` it also has a box where you tell the arm what to do, and the answer comes above
that. What you say while it is still at work changes that, or waits its turn. On the right you can read who gives what to whom: Haiku
(system 1) turns your words into a program, the code (system 0) carries that out, and Opus (system 2) only wakes up when that isn't
enough. A click on a line opens all of it: what Haiku or Opus was really given, with the pictures, what Opus thought, or the program.
Every step has its time, and what went wrong is red. Click on an earlier order to see its steps again. The joints and what is sent to
the servos are under **details**.

When the page has no link to the server it takes Stop away and says so. Then use F1, or pull the arm's 12 V plug.

Whoever has the page can move the arm, so it only answers this computer, at `localhost`. It has a layout for a phone too, but there you
need a tunnel that ends at a `localhost` of the phone's own, like `ssh -L 8020:localhost:8020`.

With the real arm it opens the webcams, through ffmpeg, so nothing else can use them. Another script can take the newest picture from
http://localhost:8020/high.jpg or `low.jpg`. One that you give to `--camera` it leaves to the arm. The outlines on the keys in the
webcam's picture are only for you: the arm doesn't use them.

`uv run agent/live.py` starts the page on its own. Then it stays open when the server ends, and finds the next one by itself.

Claude can say on it what it is thinking: `curl -d "The h was off, so I try again" localhost:8020/note`.

## What it remembers

With `--names` the arm has a memory. It is in three places on this PC, all of which you can read:

- `things.json` has what it knows about a thing: how it looks, its sides, which grips held, and what Claude found out about it.
- `moves/` has how something is done: what Claude worked out once and kept, and what you have shown it.
- `desk.jsonl` has what lay where and when, and who moved it: a line for each time.

So you can say `undo that`, `put the scissors back`, `back to how it was ten minutes ago` or `put everything back where it was`, and ask
`where was the eraser before?` or `what did you move?`. It knows that of everything that it has had between its jaws once, also when
it was you who moved it since. How it tells things apart is in `memory.py`.

## Keeping a program

A program can find things itself, with `look()` and OpenCV. Then it doesn't need Claude any more. Ask for one that works
wherever the things lie, let Claude try it a few times, and have it saved in `programs/`. It wrote this one in six minutes:

```
uv run agent/server.py --task sort --seed 7 --program agent/programs/sort.py
```

It sorted the cubes at 40 desks out of 40 that it had never seen, in about 46 s of moving each.

`play.py` is another one: it lets the arm play with what lies on the desk for as long as you like, so that a model can learn from it.
[`vla/`](../vla/README.md) has the rest of that.

## What's in here

- `server.py` is what you start: the tools Claude gets.
- `glide.py` works out how the arm gets past a row of poses without stopping at each.
- `hands.py` has the moves, `eyes.py` the camera's maths and calibration, and `typist.py` the typing.
- `memory.py` keeps the diary of the desk, and puts things back.
- `policy.py` runs the small model.
- `live.py` is the arm's page and `page/` what that is made of. `tell.py` goes between it and the server, and
  `overlay.py` finds the keyboard in the webcam's picture.
- `table.py` is the simulated desk, `tasks.py` what to ask for at it, and `exam.py` counts how often that works.
- `programs/` has what is worth keeping. `moves/`, what you have shown it, and `logs/`, every picture and program, stay on this
  PC.
