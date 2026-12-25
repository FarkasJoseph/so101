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
