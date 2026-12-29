# Models taught by the arm itself

A robot usually learns from examples that a person makes, by leading a second arm by hand. I don't have a second arm. But this one can
already pick things up by looking (that is [`agent/`](../agent/README.md)). So it plays: it puts an eraser on a card, takes it off again,
puts it somewhere else, and so on, and two cameras film it. A model learns from the films, and after that it works from the pictures
alone. Nobody tells it where anything is any more.

Two models can learn from the same films:

| | What it is | Training on my laptop | On the real arm |
|---|---|---|---|
| `small.py` | a small network of 9 million numbers. It only knows the things and the words in the films | half an hour | **17 of 18 jobs** with all its words, and the one before it 22 of 22 with half of them |
| `train.py` | [SmolVLA](https://arxiv.org/abs/2506.01844), 450 million numbers. It is a VLA (vision-language-action model): it has seen lots of robots before, but never this one | three hours | not tried yet |

The jobs came right after each other, wherever it had just put the eraser: "put the pink eraser on the note", then "left of the note", then
"on the note" again, then "in front of the note", and so on. After the one miss a script laid the eraser aside for it.

## Do it

You need the webcam on its stand and the one on the wrist, a thing to pick up (an eraser, a cap or a small box, in a strong colour that
isn't the desk's), and a flat card or note in another colour to put it on. Tape that down on all its sides, or it gets picked up too. An
Nvidia card with 6 GB is enough.

**1. Let it play for 50 minutes, and stay near it.** Start the arm as in [`agent/`](../agent/README.md#on-the-real-arm), with both cameras. If one of
them has moved since the last films, rename `vla/recordings/play` first, and calibrate the high one:

```
uv run agent/server.py --real --camera USB --wrist Innomaker --no-ask
```

Lay the eraser beside the note and ask Claude: `let the arm play with the pink eraser and the note for 50 minutes, like agent/programs/play.py`. It makes about three films
a minute, in `vla/recordings/play`, on this PC only. You can watch them: they are plain videos. STOP on its page and F1 in any window stop it.

Besides on the note it puts things left of it, right of it, in front of it and behind it, or far left of it and so on, wherever there is room. That is
all as the arm sees it: in front of the note is further away from the arm. The model learns those words too, and later goes to about the
middle of each such place.

**2. Train.** Stop the arm's server first, leave the laptop plugged in, and rename `vla/runs/small_play` if there is one from before:

```
uv run --project vla vla/small.py play
```

**3. Let it drive.** With the note and both cameras exactly where they were:

```
uv run --project vla agent/server.py --real --camera USB --wrist Innomaker --policy vla/runs/small_play
```

Ask Claude to `put the pink eraser on the note with the small model`. Claude looks whether it worked, and sends it again if it didn't. The
model stops when it pushes against something, and never moves faster than 100 degrees a second or aims more than 25 mm into the desk.

For SmolVLA it is `vla/train.py play` in step 2 and `--policy vla/runs/play` in step 3. For a bigger model on a rented card,
`uv run --project vla vla/dataset.py play` turns the same films into a LeRobot dataset.

To try it all without the real arm, use `--task note` in place of `--real` and the cameras. Those films are kept apart: train on `sim/play`,
and it is called `small_sim_play`.

## The seconds of contact

The moves in `agent/moves` are blind once they have begun. A domino that sits askew in the jaws is let go of askew, and a hand that is 4
mm higher than it believes closes over a flat one, not around it. `touch.py` is a third model, for those seconds only. "Grip" goes from
the open hand over a flat block to holding it 3 cm up, and "stand" from a block held upright over the desk to one that stands there by
itself. Five times a second it looks through the camera on the wrist and one at the side, and says how the hand should go on. Where things
go is still Claude's to say.

It has done that on the real arm since 27 December. The numbers here are from the simulated one, a hundred new tries of each kind,
judged by where everything really was:

| | the model | the moves by hand | by hand, but the lean is measured first |
|---|---|---|---|
| Grip | **99** | 94 | |
| Grip, with the hand 4 mm higher than it believes | **99** | 52 | |
| Grip, with both cameras 8 mm off | **99** | 91 | |
| Stand | **100** | 94 | 92 |
| Stand, with the hand 4 mm higher than it believes | **100** | 99 | 96 |
| Stand, with both cameras 8 mm off | **100** | 96 | 95 |
| Stand, with the block held 8 deg askew | **88**, and it kept the other 12 in the jaws | 48 | 88 |

It takes 2.5 s for either, and the moves by hand take 4. The last column looks better than it is: where the hand can't tilt far enough,
that way drops the block from up to 15 mm, and in the simulator nothing bounces.

It learns from a simulator, not from films. There one try can be had with any friction, light and camera pose, and one knows where
everything really is:

| | |
|---|---|
| `bench.py` | a piece of the simulated desk. `TOUCH` and `LOOKS` say how much changes from one try to the next: friction, motors, how far off the hand and the cameras are |
| `teacher.py` | knows where everything is, and says from any state what to do next |
| `lessons.py` | records what the teacher does, or what it would have done while the model drives, and examines the model |
| `touch.py` | the network, 7 million numbers, and its training |

```
uv run --project vla vla/lessons.py make sim_touch --minutes 40
uv run --project vla vla/touch.py sim_touch --minutes 70
uv run --project vla vla/lessons.py make sim_touch --part 1 --minutes 40 --policy vla/runs/sim_touch
uv run --project vla vla/touch.py sim_touch sim_touch:stand --minutes 80 --go-on vla/runs/sim_touch --out sim_touch_b
uv run --project vla vla/lessons.py exam --policy vla/runs/sim_touch_b
uv run --project vla vla/lessons.py exam --who hand,look
```

In the second round the model drives, and the teacher says what it should have done where it got to. The one in the table had 64,000
lessons and two and a half hours of training, on a laptop that had other things to do as well.

- **The simulator has to be as hard as the desk.** With my first guess at the friction the hand-written grip did 38 of 40 even with the
  hand 4 mm too high, so there was nothing to learn. With the friction and the give measured on the real arm it does 52 of 100. Dominoes
  now fall by how far they lean as 61 real ones did: let go of within 4 deg of upright, 29 of 31 stay up (30 of 33 real ones), from 4 to 6
  deg 8 of 14 (8 of 14 real ones).
- **It has to say what it sees.** At first it did the easy set-downs and hardly minded a lean. Since it also learns to say how the block
  really lies in the hand, it does, in real pictures too. Just before 59 real set-downs the lean it sees goes with the one measured on
  film (r = .86, and .34 early on), though it takes big ones for two thirds of what they are. Of the 26 that leaned 4 deg or more it would
  have let go of 2 right then. The hand-written move let go of them all.
- **It sees where to grip on the real desk.** In the pictures of 61 real grips it has the domino about 2 mm from where the arm's own plan
  had it.
- **It learns most from its own mistakes.** With only the teacher driving it got 13 of 16 grips: in the others it stood beside the block
  and never shut the jaws.
- **It should look often**, unlike the model above: with the hand 4 mm too high it did 20 of 24 grips looking every 0.2 s, and 15 of 24
  every 0.44 s.
- **Colours matter.** In `agent/`'s plain simulator, where the arm is yellow and the desk grey, it misjudged leans. With the arm cream,
  its brown tape and a wooden desk it stood 15 of 16 there, as many as the hand-written move.
- **Some blocks can't be brought upright there.** If the top leans away from the arm, the hand would have to point further up than its
  heel or the wrist allows. The model keeps those in the jaws and says so.

The arm's server takes it too, but **nobody has tried that on the real arm yet**. It needs the side camera where it stood for these
pictures, and somebody beside the arm:

```
uv run --project vla agent/server.py --real --camera USB --wrist Innomaker --side LifeCam --policy vla/runs/sim_touch_b
```

Claude can then call `policy("grip")`, `policy("grip by the end")` and `policy("stand")`.

## What I found out

- **It doesn't take many films.** 70 of them, made in under an hour, 34 of which showed the eraser going onto the card: 8 of 10 on the real
  arm, with the eraser laid somewhere new each time. With 129 films the next one got 22 of 24, and with 196
  the one after that got 22 of 22.
- **A new word takes 5 to 10 films.** "Left of the note" had 7 and "far left of" had 5. The rest it knows from the other films: how to pick up is the
  same for every sentence.
- **It stumbles over what it has never seen.** Just before those 18 jobs it did 6 others and got only 2 right: a phone lay in the high camera's
  picture, and in another one a camera stalled because the laptop was busy.
- **It only knows what it has seen.** Most of its misses began on the far right of the area where the arm had played, where it has the
  fewest films, or past that.
- **It has to see misses.** A model that closes its jaws beside the eraser goes home as if it were done, because that is how every film
  ends. So about a third of the picks begin with a miss on purpose, and the driver has it start over if it never held anything. Two of
  the 22 needed that.
- **The films matter more than the size.** From the same 60 films in simulation, with the eraser lying any way round, the small network got 6
  of 20 and SmolVLA 8 of 20. From 51 films with the eraser always the same way round the small one got 29 of 30.
- **It looks every two seconds.** Asked every second it hovered over the eraser and got 3 of 10 simulated desks, not 8. The arm waits a
  moment there in the films too, and in a picture the model can't see how long it has been waiting.
- A film has to end with the arm folded away. That is the only way the model can say that it is done.

And about training SmolVLA:

- It learned from arms that counted two joints the other way round. `train.py` turns those around, and then it starts out a quarter less
  wrong about this arm.
- It needs far more practice than I first gave it. After 80,000 rounds it couldn't even repeat its own examples to the
  centimetre and got none of 3 simulated desks right. After 270,000 it got 8 of 20.
- So `train.py` leaves out what LeRobot's own training does over and over. Only half of SmolVLA learns here. What the other
  half makes of a picture never changes, so that is worked out once, and each time it practises on it four times. The result
  per round is the same.
- LeRobot keeps the learning half in 16-bit numbers. A small step gets lost in those, so `train.py` uses 32.
