# A real VLA, taught by the arm itself

A VLA (vision-language-action model) looks at camera pictures and a sentence and says what the arm should do next.
[SmolVLA](https://arxiv.org/abs/2506.01844) is a small one from Hugging Face: 450 million numbers, made to run on one graphics
card. It has seen lots of robots, but never this one, so it needs examples first.

Examples usually come from a second arm that you lead by hand, and I don't have one. But the arm can already pick things up by
looking (that is [`agent/`](../agent/README.md)). So it does the job 50 times by itself, both cameras film it, and SmolVLA
learns from that. Afterwards it works from the pictures alone: nobody tells it where anything is any more.

**In simulation SIMRESULT.** On the real arm nobody has tried it yet.

## Do it

You need the webcam on its stand and the one on the wrist, a thing to pick up (an eraser, or a small box, in a strong colour that isn't the desk's), and something flat to
put it on in another colour (a sticky note). An Nvidia card with 6 GB is enough.

**1. Record, about 25 minutes, and you stay next to it.** Start the arm as in [`agent/`](../agent/README.md#on-the-real-arm),
with both cameras, and calibrate if the cameras have moved:

```
uv run agent/server.py --real --camera USB --wrist Innomaker
```

Then ask Claude: `record 50 examples of putting the eraser on the note, like agent/programs/record.py`. Once the first two or
three look right you can start the server again with `--no-ask`, so it doesn't wait for a click before each move. The examples
are kept in `vla/recordings/`, on this PC only. You can watch them: they are plain videos.

**2. Train, about TRAINTIME.** Stop the arm's server first, and leave the laptop plugged in:

```
uv run --project vla vla/train.py put_the_eraser_on_the_note
```

The first time it downloads SmolVLA, about 2 GB. It saves every 5,000 steps, so you can stop early.

**3. Let it drive.** With the cameras exactly where they were:

```
uv run --project vla agent/server.py --real --camera USB --wrist Innomaker --policy vla/runs/put_the_eraser_on_the_note
```

Ask Claude to `let the small model put the eraser on the note`. It stops when it pushes against something, and never moves
faster than 100 degrees a second or aims more than 15 mm into the desk. STOP and F1 work as always.

To see it without the real arm, leave out `--real` and the cameras and add `--task note`.

## What I found out

- **Most of the training time went into looking at the same pictures again.** The half of SmolVLA that sees doesn't learn
  here, so what it makes of a picture never changes. `train.py` works that out once and keeps it. That made it SPEEDUP times as
  fast as LeRobot's own training on this laptop, with the same number of examples.
- LeRobot keeps the learning half in 16-bit numbers. A small step gets lost in those, so `train.py` uses 32.
- An example has to end with the arm folded away. That is the only way the model can say that it is done.

For a bigger model on a rented card, `uv run --project vla vla/dataset.py put_the_eraser_on_the_note` turns the same recordings into a LeRobot
dataset.
