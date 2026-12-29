# Which mind for this arm

## What runs since 27 December

One Opus has the whole job, from the first word to the last (`brain.py`). It has replaced the hand-over from Haiku to Opus, and since 28 December every order goes to it, short ones
too. The three layers further down are how it was before.

| Part | What runs there | How often |
|---|---|---|
| The body, code | motion at 100 steps a second, stops, a path that keeps clear of what stands, grips that look once more from right above, jaws that stop when something gives way | all the time |
| The reflex, a small network trained in simulation (`vla/touch.py`), if it is loaded | the last seconds of a grip or a set-down of something like a domino: it looks through two cameras and corrects itself | 5 looks a second, 2.5 s each time |
| The list, code and SAM 3 | what lies on the desk, numbered, with place, size and turn. What the hand holds isn't on it | after each move |
| The moves, code that Opus wrote | some twenty of them, like `hold(3)`, `lay(200, 40, 90)`, `stand(2, 330, 0)`. Opus can read each, mend it, or write a new one | when called |
| The search, code (`plan.py`) | `put(3, (250, 40), "over")` says what shall be true, not how. It goes through all grips, places in between, pushes and detours, and begins only if the whole way works. Else it says what stands against it | when called, mostly under 1 s |
| The imagination, four to twelve physics copies of the desk (`twin.py`) | the rest of the plan, always, and up to four programs of the mind at once. Each begins with how things will be when the arm is through with its present move. What works there runs in three more copies with everything a few mm off, rougher or smoother, lighter or heavier, so the mind hears how sure it is. It also hears how hard a finger pressed on each thing, because nothing breaks in the copy | 3 to 10 s, and some 10 s more for how sure |
| The mind, one Opus | looks at the pictures of the move that has just ended while the arm is at the next one, plans up to four ahead, and says what to do if the present one fails | about every 5 s |
| Helpers, two more Opus that can't move the arm ([SWARM.md](SWARM.md)) | one difficult step each: they write ways to do it and leave the numbers open, and the copies try some 24 settings of each | when something is new, 30 s to 2 min |
| Practice (`learn.py`) | after a job Opus mends the move that was to blame, tries out quite different ways of what it had to work out, and practises the best one on 24 imagined desks with other sizes, places and weights | when nobody wants anything |
| The notebook | up to 100 lines of what it has found out about this arm, read when it wakes up. Only what is wrong or said twice goes, so what other jobs have taught stays | tidied after each job |

What we tried on the way, and why it went:

- **Long programs with fixed steps** failed as a whole when one step did, and nobody looked in between. That was the evening of 26 December.
- **Four Opus taking turns** each got the newest pictures and a written list of what had been tried, but none had seen the earlier pictures. One mind that stays has seen them all.
- **Hints for one task**, like how far a domino may lean, went into the body as something it measures, not into the prompt.
- **A layer in between that only supervises** wasn't built. On the evening of 28 December the arm went on 0.5 s after a grip without waiting for anybody. Of 1,654 s that it did wait, a supervisor could have saved 10 s.

In simulated domino jobs the arm stands still and waits for a thought 5 to 15% of the time, and in jobs that it has never had 10 to 40%. The rest of the thinking happens while it moves.

## The verdict of 25 December

You asked for a fight until one architecture wins. On the night to 25 December 2026 four advocates each made the best case for one, attacked the
others, and a judge who belonged to no side decided. They read papers, code and posts up to that week, and measured on this arm's own films, logs and
simulation. I checked the numbers that the verdict rests on: the web pages say what was claimed, and the local ones came out the same when I ran them again. In my own five tries, a thing shoved in the last 4 cm was missed
5 of 5 times with today's code, and taken 5 of 5 times with the new tracker (simulation).

## The winner

**Code first, with language models on top**, which is what the arm has. The judge called it clear. What has to change is what the arm sees, and how fast it
moves: it gets **one live record of the desk** in the middle, fed at camera rate, that everything else reads.

Models write the programs. They don't steer.

| Layer | What runs there | How often | What it hands on |
|---|---|---|---|
| 0, code | motion | 100 times a second | where the joints are, whether something blocks |
| | eyes: a tracker on the processor | 25 to 30 a second | where each thing is, whether it is seen, covered or gone, whether a hand is near |
| | planner and runner, `job()` | whenever the record changes | makes a list of facts true and keeps them true |
| | SAM 3 and the depth network | only for new words, lost things, and to confirm | outlines and heights |
| 1, Haiku | reads what you say | 0.6 s a sentence | facts like `("eraser", "on", "note")`, or one change to the job that is running |
| 2, Opus | works out what the arm can't do yet | when a check failed twice, or a word or a move is missing | a program, which from then on runs without it |
| | reads Haiku's plan while the arm is at it | 1.5 s for each plan | nothing if it is right, or what is wrong with it, and then the plan ends early |

## Your questions

**Is fast-rua what you want?** No. Two things share the name. [Fast-RUA](https://arxiv.org/abs/2612.06021) is a language model with 27 billion numbers that writes a few lines of
robot code, looks, and writes again: 35 of 50 tries on a real arm. It needs a much bigger graphics card, and its small version did 18% where the big one did 42%.
[FastRUA](https://fastrua.ai/blog/2026-11-realtime-rua/) is a quicker harness around GPT-6. Both make the model in the loop faster. Yours takes it out of the loop for everything that the arm already knows.

**What about Karthik's setup?** It isn't public, so nobody could look. Haiku as layer 2 did badly here: 11 of 18 in our own test in simulation, against 18 of 18 for Sonnet and Opus. And a small
distilled model as layer 1 has no gap to fill: Haiku read 43 of 51 orders right that it had never seen, 3 wrong, in 0.6 s, and hand-written rules got 5 to 7 right. Two numbers to ask him for: the seconds
from the last letter to the whole answer, and how many orders it gets right that it wasn't trained on.

You do distil, though: from Opus into programs. A paper from November calls that [program distillation, "from System 2 to System 0"](https://arxiv.org/abs/2611.19461).

**Is a VLA still worth it?** (A VLA is one network from pictures and words to motion.) Not as the core. The small one that did 22 of 22 here plays back a motion: with the eraser drawn 3 cm aside in its
pictures, its plan followed 5% of that. As one step inside a program it can pay, for what has no clean outline or has to be felt, like cloth, a cable or a drawer. On a simulated SO-101,
[code did 40 of 60, a learned policy 32, and code that handed it only the grasp 51](https://arxiv.org/abs/2610.36420). SmolVLA stops after this night's run.

**Separate vision, language and action heads?** Yes, and that is what you have: SAM 3 and the tracker see, Haiku reads, the planner and the programs act. What was missing is the record that joins them.

## Memory

What the arm knows that isn't in the newest picture. Five kinds, each in a file you can read. Only code writes places and counts. A language model may write a name, a note or a program,
never a coordinate.

| Kind | What is in it | Who writes | Who reads |
|---|---|---|---|
| Now | where each thing is, how old that is, seen, covered, held or gone, what lies on what | the eyes, the jaws | everything that moves |
| Diary | each change: when, from where to where, by the arm or a person, for which order | code | "undo that", "put it all back", "where was it?" |
| Things | words that the finder knows, size, a note, which grips held | code counts, Opus writes the notes | the planner; Haiku gets the names |
| Moves | the program, what must hold before and after, its last ten results | Opus writes, code counts | Haiku gets one line for each that needs no coordinates |
| Promises | what has to stay true, and until when | from your words | the runner |

Not seen isn't gone: only a place that is seen bare is. What is covered stays where it was. What the jaws hold moves with them. Two look-alikes swapped while covered can't be told apart, and then
it has to say so.

## What changes

`Now` and `Today` below are from 05:15 on 25 December. Since then the arm rounds its corners, watches the desk with every picture of the camera, takes words in the
middle of a job, and keeps a diary.

| Now | Verdict | Instead |
|---|---|---|
| Three layers, each waking the next only at its end | keep | and count how often each one is woken |
| `job()`, a list of facts | keep, "the best idea in the project" | words can edit it while it runs |
| Haiku reads every sentence, blind | keep | |
| Opus writes programs, never joint angles | keep | [89% against 57.5%](https://robocurve.org/) for the same kind of model without code |
| SAM 3 and depth on a map of the desk, nothing known by heart | keep | |
| A stop at every corner, pace 1.5 | change | round the corners, then twice the pace. Costs more than all models together |
| SAM 3 stops the arm because a thing "has moved" | change | two signs from the tracker: its place is bare, and it is seen elsewhere. 16 of 19 such stops were false. The main cause, two looks that mixed up their maps, is fixed since 02:47 |
| Nothing watches in the last 4 cm | change | the wrist camera looks on every grip, until the jaws shut |
| One glance a second | change | eyes at camera rate |
| A line typed while it moves is dropped | change | it changes the running job |
| `keep()` believes that a move works | change | each move keeps its last ten results, and goes back to Opus under seven |
| Haiku as layer 2, SmolVLA, the mini π1 on the real arm | drop | `pi/` stays as a lab |

## Next steps, with a number each

| Step | Your hours beside the arm | Today | Goal |
|---|---|---|---|
| End the false stops | 4 | 16 of 19 stops for nothing | 1 in 50 quiet moves |
| Round the corners, then pace 2 | 2 | 17 s for one move | 9 s, 18 of 20 within 8 mm |
| The wrist camera on every grip | 4 | 81% of grips hold | 95% |
| One record with its diary | 4 | 13 programs in a night ended on "can't see" a thing that it had held before | 2 |
| Words change the running job | 4 | never | 1.2 s from Enter to the new path |
| The meddling test, filmed | 6 | not tried | 54 of 60 |

## What would be new

**A cheap arm that finishes the job while a person keeps interfering, corrects its path and its plan in under a second, and asks no language model to do so.** The pieces exist, but apart. [One system](https://arxiv.org/abs/2612.36946) corrects its path 20 times
a second and says that it "cannot revise the fixed phase sequence when a disturbance invalidates the plan". [Another](https://arxiv.org/abs/2611.27182) notices a person in 0.24 s, and then stands still for 4.3 s while its
model thinks. In about ten searches the judge found nobody who reports reaction time, false stops and finished jobs together. That isn't proof that nobody has.

Two papers from this month come closest, both with a language model that watches while the arm moves. [RoboLive](https://arxiv.org/abs/2612.15093) finished 24 of 25 tries on a real arm, in some of which a person moved the goal. It doesn't
say how fast it reacts or how often it stops for nothing. [LiveRUA](https://arxiv.org/abs/2612.34811) stopped 90 of 90 times when it was told to or the job changed, never for nothing, but it didn't count whether the jobs got done after that.

The test takes two evenings: 60 jobs of two facts each. A die says how a person meddles: shoves the thing early or in the last 4 cm, moves the goal, undoes what is done, takes a thing away and gives it back, or
blocks the free place. Then 20 jobs in which nobody does anything, and 20 each with today's code and with Opus deciding after each upset.

## The best argument against all this

Code is weak in the last centimetres and with everything soft: [0 of 72](https://robocurve.org/blog/six-easy-tasks/) at six everyday jobs like a key in a padlock, for two top models that write code. And the big models won't stay slow. If they watch
and act in real time by summer, the trackers and rules of January were scaffolding. The judge's answer: a faster model would need the same record, the same checks and the same fast arm.

Everything they wrote, with all sources, is in `agent/logs/research/architecture.json`, on this PC only.
