# Mini π1

A tiny copy of the idea behind Physical Intelligence's π1, a model that looks through cameras, reads a sentence and moves
a robot. This one drives an SO-101 (a desk-sized 3D-printed arm with six servos), in simulation only. One network looks at
the table, reads what you ask for, says what it is doing, and moves the arm. It learned pictures, words and actions
together from the first step, starting from random numbers. It has 7.7 million parameters, about a thousandth of π1's, and
trains on a laptop's graphics card, an RTX 4050 with 6 GB.

![The final model doing four lists](film.gif)

[PI1.md](PI1.md) explains how the real one is built, and what this one leaves out.

## Talk to it

The trained model isn't in git, so make one first: see [From nothing](#from-nothing).

```
cd pi
uv run play.py runs/final/model.pt
```

Then open http://localhost:8012. The box already holds a sentence that fits the table: press go, and drag things around
while it works. Or ask about something you can see, like `where is red cube` or `what is on blue pad`.

## How it works

Over and over, until the list is done:

1. It looks at two small pictures, one of the table and one from the wrist, and reads the joint angles and your sentence.
2. It says which placement it is on: `red cube on blue pad`.
3. It starts from 16 random actions and nudges them ten times, each time toward something the expert would do (flow
   matching). That is 1.6 s of movement.
4. The arm does the first 8, and it looks again.

The expert is a program that is told where everything is, and does any list. The model has to get there from the pictures.
It learned from three kinds of data in the same run:

| | What it sees | What it learns to say or do | How much |
|---|---|---|---|
| robot | the arm doing a list | the step it is on, the next 16 actions, the table 1.6 s later | 4 hours, or 43 for the final model |
| hand | the same kind of recording, with a cartoon hand drawn in place of the arm | the step, and the table 1.6 s later | 43 hours |
| questions | a picture and a question, standing in for the internet data π1 learned from (`web` in the code) | the answer | made up as it goes |

Some things are kept from the robot on purpose: purple and orange cubes and pads, and 4 of the 16 pairs of colours, such
as a red cube on a green pad. The hand and the questions have them all. How much better it does on those than a version
that only ever had the robot's data shows what the hand and the questions taught it together.

## What each part is worth

Five versions, each trained three times for 5,000 steps (about 25 minutes). Then each drove the same 2,000 tables, 400 of
each kind, none of which it had seen. A list counts if every cube ends up on its pad, meaning the cube's middle is over it,
and stays there.

![Lists finished by each version](compare.png)

- **The hand and the questions are worth the most.** With only the robot's data its three runs finished 40, 21 and 2% of
  all lists, against 79% on average with everything. None of the three got the cube colours that the robot's data doesn't
  have: 3%, against 80%. The full version learned what purple looks like from the hand and the questions, and how to pick
  up a cube from the other colours.
- **Saying its step gets it looking sooner.** Two of the three runs that never learned to say it finished 3 and 4%. They
  lifted cubes, but the right one only one time in three, which is chance with three cubes on the table. The third
  finished 62%, and one that I trained for 12,000 steps finished 94%. So it also learns to look without that, only later.
- **Drawing the future.** 44% without it, from runs of 69, 48 and 13%. Two of those three never got the new cube colours.
  Luck alone would put one of the four versions this far behind one time in five.
- **Together from the start, or the robot's data last?** This is the idea behind "action-native". Together did better, 79%
  against 69%, but luck alone would do that 19 times in 20.

Runs of the same version ended up as much as 59 points apart, because after 5,000 steps some could tell the cubes apart and
some couldn't yet. So only the first two gaps are big enough to believe. Luck would do those 3 times in 100.

### The best one

This one got all 43 hours of robot data in place of 4, and 12,000 steps in place of 5,000. Of 400 tables of each kind, none
of which it had seen, it finished:

| | Finished | Takes |
|---|---|---|
| one placement it practised | 97% | 2.9 s |
| a pair of colours the robot never did | 97% | 2.9 s |
| a cube colour the robot never touched | 96% | 3.0 s |
| a list of two | 98% | 6.6 s |
| a list of three | 94% | 10.1 s |

The expert, which is told where everything is, takes 2.8, 6.2 and 9.5 s for lists of one, two and three.

Letting it practise added nothing. `practice.py` has it drive, and the expert shows how to carry on from wherever that got
it. After 8,000 steps of that it finished 96%, and after 8,000 more ordinary steps 98%.

### Does it do what it says?

Every time it looks, it says which placement it is on before it moves. On 60 lists of three the best model said the right
one at 99% of its looks. Then I swapped its words for another placement at the same table, and after that took them away.
It finished 58 lists with its own words, 59 with the wrong ones and 55 with none, so its words describe what it is doing
and don't steer it.

Most of the smaller versions do need theirs. I tried the first two runs of each. With everything together, one finished
46 of the 60 with its own words and none with the wrong ones, and the other didn't care (35 and 30). The versions that
get the robot's data last or never draw the future finished none with the wrong words, in all four runs, after 23 to 36
with their own. Nothing in the training asks for one or the other, so I wouldn't trust what such a model says as an
account of why it moves. `words.py` does this test.

## From nothing

Needs an NVIDIA GPU. I've only run it on Windows. `film.py` also needs ffmpeg and the Segoe UI font.

```
uv run data.py                                                           # 8 minutes, 250 MB
uv run train.py full --robot 0 --steps 12000 --name final                # about 50 minutes
```

| | |
|---|---|
| `world.py` | the table: physics, cubes, pads, and the expert |
| `render.py` | draws hundreds of tables at once on the GPU, with the arm or with a cartoon hand |
| `data.py` | records the expert, and turns recordings into batches of robot, hand and question samples |
| `model.py` | the network |
| `train.py` | trains one version of it |
| `evaluate.py` | lets it drive tables it never saw, and scores it |
| `compare.py` | trains and scores every version from a few seeds, and draws the chart above |
| `words.py` | swaps the words it says for wrong ones, and scores it again |
| `stress.py` | makes the simulation wrong in one way at a time, and scores it again |
| `practice.py` | lets it drive, and has the expert show how it would carry on from wherever that got it |
| `film.py`, `play.py` | films it, or lets you talk to it |

## Getting it onto the real arm

Not done yet. The camera on the wrist is mounted, and lining it up works in simulation.

What I could do is make the simulation wrong on purpose and count what that breaks. `stress.py` does it one thing at a time,
on 200 tables of each kind. The first model is the best one from above, which only ever saw one tidy room. The second is
the same one after 12,000 more steps in which every picture had another table top, another lamp, another arm colour, cameras
a little out of place, and joint zeros about a degree off.

| Finished, one placement / a list of three | One room | Varied rooms |
|---|---|---|
| as in training | 96% / 95% | 94% / 92% |
| a brown table | 1% / 0% | 92% / 90% |
| a table with a pattern neither has seen | 0% / 0% | 94% / 80% |
| a dimmer room | 19% / 1% | 96% / 92% |
| warm light | 82% / 74% | 92% / 88% |
| fixed camera 3 cm and 3° off | 50% / 32% | 86% / 78% |
| wrist camera 3 mm and 3° off | 70% / 48% | 96% / 84% |
| joint zeros 2° off | 76% / 65% | 89% / 78% |
| joints that stick 3 times as hard | 96% / 86% | 93% / 83% |
| pictures that arrive 0.2 s late | 93% / 92% | 94% / 91% |
| most of these at once, mildly | 0% / 0% | 80% / 59% |

A new table or lamp was what broke it, and varied rooms fix most of that for a few points on the tidy table. To make that
one, after `final`:

```
uv run train.py full --robot 0 --steps 12000 --start runs/final/model.pt --pace .7 --varied --name final-varied    # 50 minutes
```

I also put both in the simulator that [`agent/`](../agent/README.md) uses. It draws differently, its gears stick more, its
joint zeros are off, and its camera picture is bent to look like the one they learned with. With one placement at each of 60
desks, varied rooms finished 52. The 8 it missed all worked on a second go, since it draws its moves afresh every time. The
first model finished 45, close enough that the gap could be luck. Through a laptop's own camera, low and in front, varied
rooms finished 44.

What I'd do next, in this order:

1. Put a second camera on a stand, about where the simulated one is.
2. Let it drive through `agent/`, which has the stop button. It
   [lines both pictures up](../agent/README.md#with-a-small-model-under-it) with the ones the model learned with, so the wrist
   camera can sit up to about 3 cm and 20° from the simulated one, on either side of the gripper.
3. When it misses, record some real demonstrations and train on both. One project got 17 of 20 on a real SO-101 from 50
   simulated demonstrations and 10 real ones, and 5 of 20 from
   [the 10 alone](https://huggingface.co/omiya239532/so101_act_cotrain).

[Someone else](https://github.com/mintaeshkim/pick_and_place) trained in MuJoCo only, with varied pictures and the same two
cameras, and their real SO-101 placed a cube 7 times out of 10.
