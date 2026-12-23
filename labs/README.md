# Labs

One for each lecture of ETH Zürich's
[Robot Learning 2026](https://github.com/mees-robot-learning-course/ethz-course-2026) course: watch it, then spend 15 to
20 minutes with the arm finding out whether it stuck. Each lab makes you bet on what will happen before anything moves,
and each bet has a trap in it for someone who half understood.

```
uv run labs/lab01_engineer_and_pupil.py --sim     # first with a simulated arm: same lab, no props
uv run labs/lab01_engineer_and_pupil.py           # then for real
```

| After lecture | Lab | What happens | You need |
|---|---|---|---|
| 1. Introduction | [The engineer and the pupil](lab01_engineer_and_pupil.py) | One brain knows the arm's geometry, the other learns from five crosses you show it. Both poke the same targets | paper, tape, ruler, felt-tip pen |
| 2. Control and MDPs | [Chicken head](lab02_chicken_head.py) | The arm dances while the tip of its gripper stays on one spot, or knocks a marker over | a marker that stands on its end, a phone to film with |
| 3. Imitation learning | [Green light, red light](lab03_green_light.py) | You play the playground game, and two copies of you learn from it. Then each has to play alone | nothing |
| 4. Reinforcement learning I | [A minute of fidgeting](lab04_unshown_skill.py) | The arm fidgets on a strip of paper for a minute, then learns from that three times over. You say what each one will do | two sheets of paper, tape, rubber band, 30 cm ruler |
| 5. Reinforcement learning II | [Ninety-nine and a hundred and one](lab05_ninety_nine.py) | You hide a spot in the air and the arm plays hot and cold for it. Then you hand out the scores, like training a dog | an empty cup, 10 cm tall at most |
| 6. Generative models | [Round the cup](lab06_one_step.py) | It learns to pass a cup from six of your drives. Then you change one number, and find out what it was for | an empty paper cup, tape, ruler |
| 7. Sequence models | [Knock three times](lab07_knock_three_times.py) | Three brains knock on a box in secret. You count the knocks and say which one it was | a closed cardboard box, tape |
| 8. World models | [Boop](lab08_boop.py) | It learns to say where it will be before it gets there. Then you lean on it, to see if a dream can feel a finger | a finger |
| 9. Generalist policies | [Identity theft](lab09_identity_theft.py) | A turtle and a giraffe share the arm. You pull the turtle's neck up and ask it who it is | nothing |
| 10. Embodied reasoning | [The shell game](lab10_shell_game.py) | You shuffle three cups, and three brains say where the coin went. Then you grab the arm and change its mind | three paper cups that look the same, 11 cm tall at most, a coin, tape, a pen |
| 11. Open problems | [The blindfolded guesser](lab11_blindfolded_guesser.py) | It knows things by biting them. You feed it what it has never met, and bet on how sure it will be | a felt-tip pen, a marker 5 mm fatter, a box 3 to 4 cm thick, an empty mug up to 9 cm wide, paper, tape |

The times are estimates, from the length of the text, the code you write and how long the arm moves. Nobody has sat one yet.

## How a lab goes

1. Read the top of the file. It says what you need and what you write.
2. Write your part, 4 to 14 lines. The lab checks it before it starts and shows you where it is off. If you're stuck,
   `--solution` runs it with the worked answer, which is at the bottom of the file.
3. Bet, do it, compare, and answer the quiz out loud. The quiz cards say when the lecture covers each point.

The arm shows up at http://localhost:8011 while a lab runs, real or simulated. Your bets and results are kept in
`labs/notes/`, on this PC only.

## Before the first run on the real arm

None of these has touched the real arm yet. They were written and tested on a simulated one (`sim_arm.py`) that is wrong in
the ways yours is: zeros a degree off, sticky gearboxes, sagging servos.

- Stop `keys.py` first, since only one program can talk to the arm. Then `uv run keys.py --release` puts the gripper's
  limits back, or the arm won't open.
- Clear the space around it and keep a hand near the power. Nothing moves before you press Enter. Ctrl+C stops it where
  it is, still holding.
- Every path is checked first for speed, for the desk, and for the arm hitting itself. Nothing checks for cups, or you.
- Don't train anything on the laptop meanwhile. The readings come late then, and lab 8 takes that for a finger.

## Which homework is worth doing

The course's own homework covers lectures 1 to 5 only, so from lecture 6 on these labs are all there is. It has no licence,
so it is linked here and not copied.

| Homework | Do | When | Time |
|---|---|---|---|
| 1. PyTorch | If you're rusty: einsum, AdamW from scratch, one training step, LayerNorm. Save exercise 4, a tiny vision transformer, for later | after lecture 1, then 7 | 2 h, then 2 h |
| 2. Control | Exercise 1, `ik_track`: you write the inverse kinematics that `kinematics.py` leaves to scipy | after lecture 2 | 45 min |
| 3. Imitation | **Exercises 1 and 2, in full. It's the best of the four** | after lecture 3, over a weekend | 5 to 8 h |
| 4. Reinforcement | Exercise 1, then the three core functions of exercise 3 | after lecture 4, then 5 | 45 min, then 1.5 h |

On Windows, homework 3 needs `pip install tzdata`, and `scripts/train.py` stops at `args.extra_zarr`, an option nobody
defined: delete that `if` and the line under it. Its grader has no Windows build, so score with
`python scripts/eval.py --headless --num-episodes 100`. Don't run any of its policies on the real arm: they ask for jumps
it can't make.

## If you want more

Ideas that didn't get built. Any of them could be the next one:

| Lecture | |
|---|---|
| 1 | Show the arm one salute, let each generation learn only from the last, and watch it slowly bow to the table |
| 1 | Lead the arm by the hand while its brain gets slower. A tenth of a second of delay feels like weight |
| 2 | Carry a standing marker on a tray, and call the fastest trip it survives |
| 3 | Teach line following, drag the arm off course, and see which of three students knows the way back |
| 4 | Weigh empty air in eight places, announce the heaviest, and watch the imaginary treasure grow |
| 4 | Find the highest point on the desk by touch, where the clever search loses to the dumb one |
| 5 | Two arms are paid to swing far. The greedy one leaps ahead, then freezes and never gets there |
| 5 | Slide a cup 16 times, then predict how far it will go under a policy it has never tried |
| 6 | Delete one term from a diffusion sampler and the arm dots the same spot twelve times |
| 6 | Turn the arm's own wrist to choose z, and it acts out what a VAE's decoder thinks that number means |
| 7 | The same next-token model at 20 Hz and at 50 Hz: work out at what rate the robot stops moving forever |
| 7 | Three drivers race to a new target. The one that looks 50 times a second loses every round |
| 8 | Hang keys from the gripper, whip them sideways and stop them dead, first try, after practising in a dream |
| 8 | Move the limp arm round a tower, and let it work out the commands that would have made that movie |
| 9 | Two policies learn your gesture. The one with the better score slowly twists its own wrist |
| 9 | Drop a coin in a box on the fly, with a simulator choosing which of four pilots to hire |
| 10 | Think of 1, 4, 16 or 256 ways to hit a cross, and find where more thinking stops paying |
| 10 | Grope for a box with eyes shut, learning from bump or no bump. It finds one box and never the other |
| 11 | Teach two halves of a detour, then watch it draw a route nobody showed it |
| 11 | Teach it to wave, then to nod, then ask for the wave |
