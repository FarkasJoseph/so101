# Claude on the arm

You type what you want done on the desk, and the SO-101 does it: `put the eraser on the note, and the scissors left of it`. It finds
things by the words you use. Nothing has to be marked or taught first.

![Claude finds the battery for a dead remote](film.gif)

Three layers share the work, and each one wakes the next only when it is at its end:

| Layer | What it does | How long that takes |
|---|---|---|
| **0, plain code** | finds the things, plans, moves, looks whether it worked, and tries again if it didn't | 13 s to take one thing and put it elsewhere |
| **1, Haiku** | turns your sentence into moves for layer 0. It can't see | 0.6 s |
| **2, Opus** | looks, thinks, and writes a program for what the other two can't do. If that works it keeps it, and layer 1 has one more move | a minute or more, the first time |

So the big model is only there for what is new. The first time it stood my glue stick up it took 77 s. Since then that takes 19 s without it.

Nobody waits for a second opinion, but there is one: a second Opus reads each plan of Haiku's while the arm is at it already, in about 1.5 s.
If the plan leaves something out, it ends as soon as the arm is up, and Opus takes over. Why it is built like this, and what was tried against it, is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Try it

You need an Nvidia card with 3 GB to spare, [uv](https://docs.astral.sh/uv/), and Claude Code with you logged in, but no API key. This
starts a simulated arm at a desk with things on it. The first time it downloads 2 GB:

```
uv run --project vla agent/server.py --names --task one
```

Open http://localhost:8020 and type `put the red cube on the blue pad`. `--task stack --seed 4` starts at another desk, and `tasks.py`
has them all.

## What you can say

| Say | What it does |
|---|---|
| `swap the eraser and the glue stick` | whatever ends with things lying somewhere: on, next to, left of, right of, in front of, behind or away from another one. All as the arm sees it: its left is the right side of the picture |
| `put every pen on the tray, and keep it like that` | does it, and for ten minutes more puts right whatever you change |
| `hand me the scissors` | holds them out to its left. Pull a little, and it lets go |
| `undo that`, `put everything back as it was ten minutes ago`, `where was the eraser before?` | goes by its diary of the desk, which has all that it has ever held, also when it was you who moved it since |
| `put the blue case on the note` | if the camera has no word for a thing, Opus points it out in the picture. From then on that is its name |
| `find out how to hold the compass` | takes something new again and again until it knows which grips hold |
| `stand the glue stick up`, `unscrew the candle's lid` | moves that Opus has worked out before |
| `let's play noughts and crosses`, `draw a Christmas tree` | games that lie ready in `moves/`. It can also copy what you build |
| `dump the cup out, knock the dominoes down in a row, and put it all back` | three moves that it knows, one after the other: `pour_cup`, `topple_row` and `pack_cup`. What fails it does once more by itself, before it wakes anybody |
| anything else | wakes Opus |

You can go on talking while it moves. `no, on the yellow one` changes what it is doing within about two seconds, and `when you're done, hand me the
pen` waits its turn. While Opus is at work, all that you say waits until it is done, and only Stop ends it.

**To stop it:** the red button on the page, or F1, F2, F3, F4 or F6 in any window. `stop` in the box does it too. It holds where it is, with
what it carries, and goes on when you press **Go on**. If the jaws have hold of a finger, pull the arm's 12 V plug, with a hand under the arm.

## On the real arm

It needs a webcam that looks at the desk from the front: about 45 cm out from the arm's base, 50 cm up, facing the arm. A $20 one on a
stand will do. A second one on the wrist helps with things 2 to 5 cm tall: over those the arm looks once more. That needs
`calibration/wrist.json`, which says how the camera sits, and nothing here can make that yet. Turn off what crops a webcam's picture to follow your face (in Windows: Settings, Bluetooth & devices, Cameras). A crop that moves spoils the calibration,
and nothing would tell you.

1. Clear away what is tall or fragile. Stop `keys.py`, let go with `uv run keys.py --release`, and put the arm in its rest pose. The same
   goes for starting this a second time: `--release` puts the gripper's limits back, or the arm won't open.
2. `uv run --project vla agent/server.py --real --names --camera USB --wrist Innomaker --pace 1.5`, with a part of what Windows calls your
   webcams. A wrong one makes it list them all. If you sit at the arm's left, add `--left 42`: its base won't turn further towards you than that.
3. The first time, and whenever the camera has moved: type `calibrate the camera` and press **Go on**. The arm shows its fingertip in 16
   places, touching the desk in ten of them, and Opus says where it sees it. That takes two minutes.
4. Put something on the desk and ask for it.

No printed arm is quite like its drawing. Everything here was measured with the wrist at -90 degrees. With the wrist turned by 90 from there,
my arm's hand hangs askew by nearly 4: its fingertips are 6 mm from where the arm thought, and what its camera sees of the desk is 15 mm off.
Dominoes are taken 5 mm from their end, so the arm missed 14 of 25 grips like that, most of them at two spots that it tried again and again, and 9 of 56 otherwise. `wrist_axis` in the arm's calibration says
how the hand really turns. The server compares what both cameras see of the desk's grain as it works, and prints how far a turned one is off.

Before every move the page shows what the arm is going for, and waits for you to press the green button. Folding itself away, and opening or
shutting its jaws, it does without asking. Once you trust it, start it with `--no-ask`.

While it takes a thing by its name and puts it down, it watches the desk with every picture of the camera. When a hand reaches in, or that
thing or its goal isn't where it lay, it stops, looks again and goes on from there. **Keep your hands away all the same.** It doesn't look for
them in the last 2 cm over the desk, nor while it draws, stands something up, pushes or drags, unscrews or calibrates, nor in anything else
that Opus has put together from single moves. And it takes up to half a second to see a hand that comes in from the front, and never sees a
fingertip. If it keeps stopping for a hand that isn't there, with
the sun on the desk for instance, `--no-watch` makes it look only before it sets off.

## What it can't do

- Take things that are wider than 6 cm where it grips them, or lie further than 33 cm from its base, or have no room for a finger on both
  sides.
- Anything that has to fit with less than 5 mm to spare, like plugs, zips and keys: that is how far off it typically puts things down.
- Cloth, and whatever else has no clear outline.
- Hold something with one hand and work on it with the other.

After it has run into something it waits for a person. It sees whatever the camera sees, so mind what is on the desk.

## How well it does

In simulation, with things in new places each time: 10 of 10 single moves, 6 of 6 swaps and rounds of three, and 6 of 6 when somebody moved the
thing or its goal while the arm was on its way. It undid 11 of 12 orders, with a person who moved things in between. For the other one the old place was taken, and it said so.

On my real desk 81% of its grips held on the night to 25 December, before most of this was built. That night it learnt to handle a glue
stick, a compass and the case of my earbuds, which it had never seen. [TASKS.md](TASKS.md) says what else it might do, and how likely
that is, and [MORE.md](MORE.md#what-the-real-arm-taught-me) what the real arm taught me.

## One mind for a whole job

For long jobs start `brain.py` beside the server. One Opus then stays on the job from the first word to the last, and remembers all of it:

```
uv run --project vla agent/brain.py --stay
```

The server needs `--camera`, `--wrist` and `--alone` for this. With `--alone`, what you say after a stop counts as Go on.

- **It thinks while the arm moves.** With each move that ends it gets the pictures and what the arm felt. By then the arm is at the next move, so
  nobody waits for a thought that comes in time. It plans up to four moves ahead, says what to do if the present one fails, and can break that off.
- **It isn't bound to ready moves.** It has some twenty of them ([acts.py](acts.py)), and when none will do it writes its own, or reads
  one that keeps failing and mends it.
- **It keeps a notebook**, `notebook.txt`: what it has found out about this arm, with how often that was seen. It reads that when it wakes up, and
  tidies it after each job. With `--stay` it is awake before you say anything, and starts on an order in about 3 s.
- **Fragile things get a closer look.** A camera at the side (`--side` on the server) tells how far a standing domino leans before the jaws open. If
  that is too much, the arm straightens it, or keeps hold of it and asks the brain.
- **The hand keeps clear of what stands.** Each path is checked against the list of things on the desk first.
- **The last seconds can be a reflex.** Start the server with `--side` and `--policy vla/runs/sim_touch`, and a small network does the end of each
  grip and set-down of something like a domino. It looks five times a second, where the hand-written move looks once and then goes on blindly. It has
  learnt that [in simulation](../vla/README.md#the-seconds-of-contact), and has done them on the real arm since 27 December. What it hasn't learnt is done by hand as before.

## The arm's page

`server.py` starts `live.py`, and that is the page on http://localhost:8020. On the left are the desk, with what the arm sees and what it aims
at drawn in, and what you and the arm have said. When the arm needs something from you, it says so there, with a button if there is something
to press. A green one makes the arm move right away.

On the right you can read who gives what to whom: you to Haiku, Haiku to the code, the code back to Haiku, Haiku to Opus, with every step of
the arm in between and how long each took. A click on a line opens all of it: what Haiku or Opus was really given, with the pictures, what
Opus thought, or the program. What went wrong is red. Click on an earlier order to see its steps again. The joints and what is sent to the
servos are under **details**.

While `brain.py` is at the arm the page shows that instead, in large words: what the brain sees, what the arm does and why, what it will do if
that fails, and the next moves. Under the desk runs the last minute: what you said, each thought, and each move, so one sees that it thinks while
the arm moves. Blue is when the eyes looked, and violet when the trained reflex had the hand. Below that is the newest line of its notebook, and the thought that wrote it has a pencil. Beside the pictures is what came of each
move so far. Red is what failed, or what the brain broke off. The outlines on the desk are the numbered list that it goes by: filled is what the
arm is at, dashed what comes next. The mouse over a thought or a move shows the rest of it.

When the page has no link to the server it takes Stop away and says so. Then use F1, or pull the arm's 12 V plug.

Whoever has the page can move the arm, so it only answers this computer, at `localhost`. It has a layout for a phone too, but there you
need a tunnel that ends at a `localhost` of the phone's own, like `ssh -L 8020:localhost:8020`.

`uv run agent/phone.py` is the way in for a phone on the same wifi: it prints a link, and saves it as a QR picture in `calibration/phone.png`.
The phone gets the desk and wrist cameras, what is at work, the conversation, a box for orders, Go on and Stop. `live.py` still only answers
this computer, and `phone.py` passes things on to it, so you can start and stop it while the arm is working. Only who has the link gets in:
delete `calibration/phone.key` for a new one. It is plain http, so anyone who can read your wifi's traffic can read the link too, and the
phone's browser won't let the page keep the screen on.

## What it remembers

All of this stays on this PC, in files that you can read:

- `things.json` has what it knows about a thing: how it looks, its sides, which grips held, and what Opus found out about it.
- `moves/` has how something is done: what Opus worked out once and kept, and what you have shown it.
- `desk.jsonl` is the diary: what lay where and when, and who moved it. Only plain code writes in it.
- `logs/` has every picture and program, and `logs/orders.jsonl` what was asked and who answered what.

## Having a skill practise

A move that Opus has kept worked at least once, on one desk. This tries it at many simulated ones, with no arm and no graphics card:

```
uv run agent/practice.py stand_up 'stand_up("stick")' "Stand the stick up on its end" --things "stick,cup:2"
```

Opus first writes a test from your order, which goes by where things really are in the simulator. It prints that: read it, because all the
numbers hang on it. Then the move runs at 12 desks, with things of other proportions in other places each time. Opus reads what went wrong and
mends it, three times at most, and each new version has to beat the best one at desks that neither has seen. The winner goes into `moves/`
only if it also beats the one it began with at a last 12, and the old one stays beside it as `.before`. `practised.json` keeps how often it
worked, and Haiku and Opus are told that with the move.

`--rounds` and `--desks` change the numbers. One desk more or less in 12 can be chance. The simulated things are plain boxes, rods and pads.

## How good is a move?

```
uv run agent/rate.py 'stand_up("domino")' --things "domino,eraser,clear plastic cup"
uv run agent/rate.py 'pour_cup()' 'topple_row(name="domino", knock=True)' 'pack_cup("domino", "eraser")' --desks 8
```

This runs it at random simulated desks, four at once, and says how often it came out right, how long the arm takes, and what went wrong most often, with
a picture of each. It goes by where the simulator has everything and never by what the arm says. The desks are the same each time, so run it before and
after a change. For a move that it has no goal for, `--right` takes one in Python, `--things` says what lies there, and `--help` has the rest.

How far to trust it: `uv run agent/fidelity.py` has the simulated arm do again what the real one did on 26 December 2026, and prints both side by side.
Run it after any change to `table.py`, `pretend.py` or `labs/sim_arm.py`.

## Other ways to use it

[MORE.md](MORE.md) has them: Claude Code itself on the arm, going by what it sees in the pictures. Showing it a move by hand. Having it type
an email on your keyboard. A small model under it that has learnt from the arm's own films. Programs that run without any model.

## What's in here

- `server.py` is what you start. It has all that a program can call.
- `brain.py` is the one mind for a whole job, `acts.py` its ready moves, and `record.py` the numbered list of what lies on the desk.
- `quick.py` is Haiku and Opus, and who gets asked when.
- `sight.py` finds things by words, on a map of the desk, and `names.py` plans on that map: how to take a thing, and where there is room for it.
- `watch.py` watches the desk while the arm moves, and `memory.py` keeps the diary.
- `hands.py` moves the arm, and `glide.py` keeps it from stopping at every corner. `eyes.py` has the camera's maths and calibration.
- `live.py` is the arm's page and `page/` what that is made of. `tell.py` goes between it and the server.
- `phone.py` and `phone.html` are the page for a phone.
- `table.py` is the simulated desk, and `tasks.py` what to ask for at it.
- `practice.py` has moves practise in simulation, at the desks of `pretend.py`. `rate.py` counts how often one works there, by what `truth.py` has recorded, and
  `fidelity.py` holds the simulator against the real arm's recordings in `real.json`.
- `typist.py`, `overlay.py`, `policy.py`, `exam.py` and `programs/` belong to [the other ways](MORE.md).
