# Other ways to use it

What came before the arm's page and its three layers, and still works. How to start and stop the real arm is in [README.md](README.md#on-the-real-arm).

## Claude Code itself, by what it sees

Without `--names` the arm needs no graphics card, and Claude Code is the only mind it has. Start a simulated arm with

```
uv run agent/server.py
```

and in a second terminal, in this folder:

```
claude --mcp-config agent/mcp.json
```

Each time you start the server again, start this again too: Claude only asks once what the arm can do. Then tell it what you want, like `tidy the desk
up a bit`.

1. Claude gets a picture of the desk, 1280 by 720.
2. It says where things are in pixels, and puts a few moves in a Python program: `pick`, `place`, `push`, and `look` for a new picture.
3. `eyes.py` turns the pixels into places on the desk, and `hands.py` moves the arm there. It comes down slowly and stops when it lands on
   something. Afterwards it says how wide the thing between its fingers is, or that there is nothing.
4. The arm folds itself away, and Claude gets a new picture to check.

Claude needs some seconds to think, and by then a picture can be old. So before a program starts, plain code compares the desk with the
last picture Claude got. If something has moved, the arm stays where it is and Claude gets the new picture.

It writes programs because that did better on real robots: with the same model, 89 points out of 100 against 57.5 for one
move at a time ([Robocurve](https://robocurve.org/)). Part of that gap may be the limits: the one-move runs were stopped after
40 calls to the model, and the programs had 20 minutes and no such cap.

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
2. Start it [like this](README.md#on-the-real-arm), but with `uv run agent/server.py --real`.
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

## Keeping a program

A program can find things itself, with `look()` and OpenCV. Then it doesn't need Claude any more. Ask for one that works
wherever the things lie, let Claude try it a few times, and have it saved in `programs/`. It wrote this one in six minutes:

```
uv run agent/server.py --task sort --seed 7 --program agent/programs/sort.py
```

It sorted the cubes at 40 desks out of 40 that it had never seen, in about 46 s of moving each.

`play.py` is another one: it lets the arm play with what lies on the desk for as long as you like, so that a model can learn from it.
[`vla/`](../vla/README.md) has the rest of that.

## What the real arm taught me

Six things that the simulation didn't have:

- A motor that has stood still for a while only looks where it is ten times a second, so its next move starts blind and jumps a few
  degrees too far.
- Every joint lags a little, and that looks like running into something.
- In the air the arm's idea of where its tip is doesn't quite fit with the one on the desk: they are about a centimetre apart. So the
  camera is calibrated mostly on places where the arm touches the desk.
- Jaws that shut hard on nothing can wedge their finger into its socket. After about twenty times mine were stuck, and the finger had to be
  unscrewed. Now they only press lightly when there is nothing between them.
- Printed fingers bend when they squeeze. The jaws took my 22 mm eraser for 15 mm, so everything landed 7 mm to one side. `bend` in
  `calibration/eye.json` makes up for that. For another arm, have it pick up something you've measured: `bend` is how many mm it says too
  little.
- A cable on the wrist has an end. At −145 degrees my wrist camera's plug came out, so with `--wrist` the wrist stays between −110 and 40.

## More about the page

With the real arm it opens the webcams, through ffmpeg, so nothing else can use them. Another script can take the newest picture from
http://localhost:8020/high.jpg or `low.jpg`. One that you give to `--camera` it leaves to the arm.

`uv run agent/live.py` starts the page on its own. Then it stays open when the server ends, and finds the next one by itself.
