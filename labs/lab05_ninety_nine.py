"""Lab 5. Ninety-nine and a hundred and one              after lecture 5, Reinforcement Learning II

You hide a spot in the air and the arm plays hot and cold for it. It tries somewhere, hears a score out of 100, and that
number is all it ever learns. Two learners get the same start and the same luck, but one of them does a subtraction
first. At the end you hand out the scores yourself, and train the arm the way you would train a dog.

You need    an empty cup, 10 cm tall at most, and 40 cm of clear space around the arm. About 20 minutes
You write   plain(), centred() and step(), 4 lines
The idea    the policy gradient, grad log pi times the return (13:21), and what a baseline changes (17:55 to 21:32)
"""
import numpy as np

import kit

SPREAD, STEP = 5, 4  # deg: how far a try strays from the aim in each joint, and how far each arrow moves the aim
TRIES, ARROWS = 5, 10  # tries for each arrow, arrows for each learner
HOLD = [45, 20, 0]  # the elbow and wrist stay like this: the arm only turns and tilts, both at the shoulder


# ---- your part -------------------------------------------------------------------------------------------------------

def plain(tries, aim, scores):
    """The policy gradient from one batch: an arrow (2,) that says where to move the aim (2,), this policy's theta. The tries
    (n, 2) came from a bell curve around the aim, in degrees:    log pi(try) = -|try - aim|^2 / (2 SPREAD^2) + a constant.
    Take the gradient of that with respect to the aim, for each try. Multiply each by its try's score (n,), and average
    over the tries. scores[:, None] lines the scores up with the rows of tries."""
    raise NotImplementedError


def centred(tries, aim, scores):
    """The same arrow with a baseline: the average of these scores comes off every one of them first. It may use plain()."""
    raise NotImplementedError


def step(aim, arrow):
    """Follow the arrow: return a new aim (2,), STEP degrees from the old one however long the arrow is. More score is better."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global plain, centred, step
    aim, tries, scores = np.array([0., -55]), np.array([[3., -52], [-4, -49], [1, -63]]), np.array([95., 93, 96])
    plain = lab.yours(plain, worked_plain, (tries, aim, scores))
    centred = lab.yours(centred, worked_centred, (tries, aim, scores))
    step = lab.yours(step, worked_step, (aim, np.array([3., -4])), (aim, np.array([-.01, .02])))

    lab.say(f"""
Only the shoulder moves: it turns and tilts. The arm's whole brain is an aim, those two angles, and its tries land around
that with a random wobble of about {SPREAD} degrees in each, 2 cm at the jaw's tip. It starts about 10 cm from your spot. A try
scores 100, less 0.2 for each degree it is off, so about 95 at first. After {TRIES} tries it works out an arrow and moves its
aim {STEP} degrees along it, nearly 2 cm. "plain" uses the scores as they are, "centred" takes the average of the {TRIES} off first.""")
    bets = [lab.bet(f"Of plain's {ARROWS} arrows, how many point toward the spot rather than away from it?", f"0 to {ARROWS}", 8),
            lab.bet("How far from the spot does plain end?", "cm", 6),
            lab.bet("And centred?", "cm", 2),
            lab.bet("Take 200 points off every score, so every try is a punishment. How far from the spot does plain end?", "cm", 20),
            lab.bet(f"Instead, give plain 500 tries for each arrow. How many of its {ARROWS} arrows point toward the spot?", f"0 to {ARROWS}", 9)]

    lab.on()
    spot = lab.teach("Lead the gripper to a secret spot in the air, in front of the arm and 20 to 25 cm over the desk. Only the shoulder\n"
                     "   is loose. Press Enter there, then let go: it holds by itself, and comes back in if that was too far out.",
                     [25, -46, *HOLD], limp=kit.ARM[:2])[:2]
    spot = np.clip(spot, [-40, -60], [40, -40])  # leaves room around it
    start = spot - [20, 15]  # higher, and to the arm's left
    pose = lambda a: [*np.clip(a, [-80, -90], [80, -25]), *HOLD]  # the tip stays 12 cm over the desk or more: over the cup
    tip = lambda a: lab.tip(pose(a))
    cm = lambda a, b: np.linalg.norm(tip(a) - tip(b)) / 10
    judge = lambda q: 100 - np.linalg.norm(q - spot, axis=-1) / 5
    lab.hold()
    lab.wait(1)  # time to let go
    lab.go(pose(spot))
    lab.view.dots("the spot", tip(spot), (0, 184, 148))
    lab.view.line("straight down", [tip(spot), tip(spot) * [1, 1, 0]], (0, 184, 148))
    lab.view.box("cup", *tip(spot)[:2], 80, 80, 100)
    lab.ready("Stand the cup right under the jaw's tip. That marks the spot, for your eyes only. Next, ten times over, the arm stops\n"
              "   at its aim, makes five quick tries around it, and moves its aim along the arrow.", "Hands off, press Enter and watch.")

    def visit(t, score):  # the arm makes one try, and is scored on where its joints say it ended up
        lab.go(pose(t))
        lab.wait(.15)
        points = score(lab.q()[:2])
        lab.view.light("#00b894", f"{points:.3g}")
        return points

    def follow(name, aims, tries, color):  # the page shows the five tries and the new arrow, then the arm goes along it
        lab.view.dots("tries", [tip(t) for t in tries], color, 5)
        lab.view.line(name, [tip(a) for a in aims], color, 3)
        lab.go(pose(aims[-1]))
        lab.wait(.5)

    got = {}
    for name, arrow_from, color in (("plain", plain, (37, 125, 224)), ("centred", centred, (244, 114, 48))):
        lab.go(pose(start))
        lab.say(f"\n{name}\n   the five scores                  arrow misses the spot by   the middle of the five by   the aim is now")
        aims, hits, luck = [start], 0, np.random.default_rng(lab.args.seed)  # the same luck for both. --seed 1 deals another
        for aim, tries, scores in learn(arrow_from, lambda tries: np.array([visit(t, judge) for t in tries]), start, luck):
            off, off_middle = [angle(aim - aims[-1], way - aims[-1]) for way in (spot, tries.mean(0))]
            hits += off < 90
            aims.append(aim)
            follow(name, aims, tries, color)
            lab.say("   " + "  ".join(f"{s:4.1f}" for s in scores) + f"{off:24.0f} deg{off_middle:23.0f} deg{cm(aim, spot):11.1f} cm from the spot")
        got[name] = hits, round(cm(aim, spot), 1)
        lab.ready(f"This is where {name} thinks the spot is, {cm(aim, spot):.0f} cm off. {hits} of its {ARROWS} arrows pointed toward it.",
                  "Compare with your cup, then press Enter.")

    lab.say("\nWas that just luck? The same again without the arm, a thousand times each.")
    rng = np.random.default_rng(lab.args.seed)

    def typical(arrow_from=worked_plain, less=0, n=TRIES, runs=1000):  # arrows toward the spot, and how many cm away it ends
        lives = np.array([[start] + [aim for aim, *_ in learn(arrow_from, lambda tries: judge(tries) - less, start, rng, n)]
                          for _ in range(runs)])
        toward = ARROWS * np.mean(angle(np.diff(lives, axis=1), spot - lives[:, :-1]) < 90)
        return round(toward, 1), round(np.median([cm(aims[-1], spot) for aims in lives]), 1)

    toward, end = typical()  # by the worked answers, which give what yours give and stay quick if yours has a loop in it
    lab.reveal([("plain: arrows toward the spot", bets[0], got["plain"][0], toward),
                ("plain: ends, cm away", bets[1], got["plain"][1], end),
                ("centred: ends, cm away", bets[2], got["centred"][1], typical(worked_centred)[1]),
                ("plain, 200 off: ends, cm away", bets[3], "", typical(less=200)[1]),
                ("plain, 500 tries: arrows toward the spot", bets[4], "", typical(n=500)[0])], ("", "you said", "the arm", "typical"))
    lab.say(f"""
What happened
  Plain       Good tries pull the aim, bad ones push it, says 15:23. With scores near 95 all five pull, the bad ones nearly
              as hard. So the arrow points at the middle of the five, wherever they landed: for your spot, a coin flip.
  Centred     Now the bad ones do push, and the middle of the five drops out. Compare the top rows of the two tables: the
              same five tries, but only plain's arrow follows their middle.
  200 off     Now all five push, and the arrow points away from their middle. Still a coin flip. What hurts is scores far
              from zero and nearly alike (19:28): with only 100 off they sit near -5, and plain ends {typical(less=100)[1]} cm away.
  500 tries   On average plain's arrow and centred's point the same way (21:01). But 100 times the tries only cut plain's
              noise to a tenth. With 20,000 for each arrow, about 3 hours of them at this arm's pace, it ends {typical(n=20000, runs=50)[1]} cm away:
              nearly as good as centred with five.""")

    lab.ready("Now you are the score. Think of a new place for the jaw's tip, a hand's width higher or to one side, and tell\n"
              "   nobody. After each of 30 tries type 0 to 9: where it is now is a 3, colder is less, right there a 9.", "Enter when you have one.")
    wish = aim - [18, 10]  # what the simulated you has in mind. It misjudges by a point or so
    liked = lambda q: float(lab.ask("0 to 9:", round(np.clip(9 - np.linalg.norm(q - wish) / 3.4 + rng.normal(), 0, 9)), list("0123456789")))
    aims = [aim]  # it carries on from where centred ended
    for k, (aim, tries, _) in enumerate(learn(centred, lambda tries: np.array([visit(t, liked) for t in tries]), aim, rng, arrows=6), 1):
        aims.append(aim)
        follow("yours", aims, tries, (160, 79, 208))
        lab.say(f"   Arrow {k} of 6, and its new aim. Warmer?")
    left = lab.ask("Roughly how many cm is the jaw's tip from your place now?", f"{cm(lab.q()[:2], wish):.1f}").rstrip(" cm")
    lab.say(f"   {left} cm off, and all it had was your 30 numbers. Nobody can differentiate you, and nobody had to: the arm only\n"
            "   differentiates its own log pi, and your number multiplies it (10:47).")

    lab.quiz(
        ("All five tries score exactly 95. What does each learner do next?",
         "Centred stays put: every weight is zero. Plain steps anyway, toward the middle of its five tries.", "19:59"),
        ("Would a much smaller step have saved plain?",
         "Yes, it averages many arrows into one. But the best size needs about 70,000 tries before it's usually within 4 cm. Centred needs 25.", "14:22"),
        ("The arm now starts somewhere new each time, and some starts are harder than others. What should come off the score?",
         "What it usually gets from there, V(s). The rest is the advantage: better or worse than usual.", "23:06"),
        ("Why can't the next arrow use the last five tries again?",
         "The formula averages over tries from the current aim. Old ones need reweighting: importance sampling.", "24:40 and 25:41"))


def learn(arrow_from, score, aim, rng, n=TRIES, arrows=ARROWS):
    """One learner's life, an arrow at a time: n tries around its aim, their scores, an arrow, a step along it."""
    for _ in range(arrows):
        tries = aim + SPREAD * rng.standard_normal((n, 2))
        scores = score(tries)
        arrow = arrow_from(tries, aim, scores)
        aim = step(aim, arrow) if np.abs(arrow).max() > 1e-9 else aim  # no arrow, no step. Rounding can leave 1e-15 of one
        yield aim, tries, scores


def angle(a, b):
    """Degrees between two directions."""
    return np.degrees(np.arccos(np.sum(a * b, -1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)))


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_plain(tries, aim, scores):
    pull = (tries - aim) / SPREAD ** 2  # the gradient of log pi: each try pulls the aim toward itself
    return (pull * scores[:, None]).mean(0)


def worked_centred(tries, aim, scores):
    return worked_plain(tries, aim, scores - scores.mean())


def worked_step(aim, arrow):
    return aim + STEP * arrow / np.linalg.norm(arrow)


if __name__ == "__main__":
    with kit.Lab(__doc__, start=(0, -55, *HOLD)) as lab:
        main(lab)
