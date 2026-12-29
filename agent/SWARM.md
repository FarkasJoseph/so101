# Many minds, one arm

How several Claude sessions and a dozen physics simulations work on one robot job at the same time, what that has brought so far, and how to use the same setup for another robot.

In short: the simulations are worth it, and so is a second Opus that only checks. Helpers that work something out during a job haven't brought anything yet, so they are off unless you ask for them.

Only one mind ever moves the arm. Everything else happens beside it, so the arm never waits for the swarm.

| Who | How many | What it does |
|---|---|---|
| **The mind** | 1 Opus, one conversation for the whole job | Looks at the newest pictures every few seconds, plans up to four moves ahead, and stops what goes wrong |
| **The quick eyes** | 1 Opus that forgets everything after each question | Answers "is this so?" about the newest pictures, in about a second: does the hand hold the domino, does it stand |
| **The helpers** | 2 Opus, only with `--helpers 2`, and only while there is something to work out | Get one difficult step each. They can't move anything. They write ways to do it, and try them out in the copies |
| **The copies** | 4 to 12 processes with MuJoCo, as many as there is memory for (0.35 GB each) | Play programs through on a copy of the desk, about eight times as fast as the arm. No language model in them |
| **The learner** | 1 Opus after a job | Mends the move that was to blame, or writes down a new one, and tries it on 24 imagined desks |

## What goes through the copies

1. **What the arm has just begun.** The copy is through with it before the arm is. If something falls over there, the mind hears of it in time to stop.
2. **The rest of the plan,** each step from how things will be after the one before. The next step also runs in three more copies with everything a few mm off, lighter or heavier, smoother or rougher. The mind hears "in 2 of 3 it ended the same".
3. **What the mind wants to know:** up to four programs of its own at once.
4. **The helpers' sweeps.** A helper doesn't work out numbers. It writes a function, says between which limits each number may be, and what has to be true in the end:

   ```json
   {"code": "def lift_by_rim_1(n, z=60, tilt=0): ...", "call": "lift_by_rim_1(4)", "vary": {"z": [40, 70], "tilt": [0, 30]}}
   ```

   with a line `gives: held and not t["tipped"]` in its docstring. The copies then try twelve sets of numbers spread between those limits, and twelve more around the best ones. The helper gets back how many did it, from where to where each number may go, why the others failed, and six pictures of the best one. What has worked goes to the mind as a function that it only has to call.

## Why it is built like this

- **Writing is what costs time.** An answer takes Opus 2.9 s, and 8.4 s more for every 1,000 characters that it writes. A program of ten lines is 5 s in which the arm may stand still. So the mind should call things that others have written, and the numbers should come from the simulation.
- **The copies were never the limit.** On the evening before, six of them were idle 89 % of the time, and four of five steps began without anybody having tried them first, because the one mind had to write every idea itself between two thoughts. That was the reason to give it helpers.
- **A copy has to be small.** The arm's own 3D files have 322,000 triangles, and a copy loads them four times. `light.py` leaves 24,000 of them and each part's hull. A copy then takes 0.35 GB instead of 0.8, a short program 0.8 s instead of 2.2, and 57 of 58 real programs ended the same as with the full model.
- **A copy says what surely won't work.** Where all shaken copies agreed, the arm ended up the same in 68 to 77 % of cases, and in 17 to 25 % where they didn't. It is weak at what holds between the fingers.
- **An answer that comes too late is worse than none.** If the arm has gone on, the running thought is broken off (`{"type": "control_request", "request": {"subtype": "interrupt"}}` to `claude -p`, 0.01 s) and a new one begins with what happened. Claude Code then writes "[Request interrupted by user]" into the conversation, so the next message has to say that it wasn't the user. Opus 5.5 stopped working for good because of that line.

## What it has brought

**The copies.** On the real arm a bottle that was to be put upside down fell four times. Once the mind could try that in the copies first, it stood at the first try. At a simulated desk it hid a cube under an upside-down
cup, which it had never done: it wrote two functions, mended them in the copies until they worked there, and then the arm did it once and got it right.

**The quick eyes.** On 121 simulated moments they caught 56 of 61 failures and raised 2 false alarms in 60, in 1.1 s. Nothing smaller was good enough: Sonnet had 14 false alarms, Haiku 39, GPT-6-Luna 41. Less picture doesn't
make them quicker either: at half the size it took 1.0 s and there were 8 false alarms. Nearly all of that second is the time until the first letter.

**The helpers: nothing so far.** Six orders that the arm had never had, each at the same simulated desk once by one mind alone and once with two helpers, cut off after 480 s:

| Order | Alone | With two helpers |
|---|---|---|
| The clear cup is standing upside down. Turn it the right way up | not done | not done |
| Stand the cup up | 199 s | 252 s |
| Hide the blue cube under the cup | not done | 458 s |
| Put a lid on the cup: lay the eraser across its open top | 278 s | not done |
| Lean a domino against the cup, so that it stays standing at a slant | not done | not done |
| Put the marker into the cup | not done | not done |

In these the helpers went through 29 rounds and tried 46 ways, each with up to 24 settings, and never found one that the mind could call. (The cube got under the cup by the mind's own functions.) What stood in their way:

- A round takes a helper 60 to 150 s, for it writes three functions of twenty lines. That makes two or three rounds, and by then the desk isn't as it was.
- Most of their ways ended at once, at a place that the arm can't reach. All 24 settings of it, because that number wasn't among those it had left open.

**Practice between jobs** uses the same copies, and there nobody waits. The real arm missed a domino beside its base nine times, and after five minutes of practice it fetched it and stood it up in 143 s. What works on imagined desks
doesn't always work on the next one, though. After a job with the upside-down cup the learner wrote `lay_cup()`, which did it on 12 of 14 imagined desks, and at the next simulated desk it lost the cup three times. With its notes the mind
got that cup up in two of three jobs, against one of four without them.

## How to try it

```
uv run --project vla agent/simulated.py upside --seed 11
uv run --project vla agent/brain.py --helpers 2 "The clear cup is standing upside down. Turn it the right way up."
```

`--helpers 0` is one mind alone, `--copies` says how many copies there are. All of it runs on a Claude subscription through `claude -p`, no API key.

For another robot you need three things: a simulation that can start from a list of what lies where and run the same program that the robot runs, a check in Python of what should be true in the end, and one process that owns the robot. The prompts are in `brain.py`: `JOB` for a helper, `EYES` for the quick eyes, `BRAIN` for the mind. `simulated.py` is a simulated desk to try all of that at, without a robot.
