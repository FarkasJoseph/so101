"""Lab 5. Ninety-nine and a hundred and one              after lecture 5, Reinforcement Learning II

You hide a spot in the air and the arm plays hot and cold for it. It tries somewhere, hears a score out of 100, and that
number is all it ever learns. Two learners get the same start and the same luck, but one of them does a subtraction
first. At the end you hand out the scores yourself, and train the arm the way you would train a dog.

You need    a cup, 10 cm tall at most, and 40 cm of clear space around the arm. About 20 minutes
You write   plain(), centred() and step(), 4 lines
The idea    the policy gradient, grad log pi times the return (13:21), and what a baseline changes (17:55 to 21:32)
"""
import numpy as np

import kit

SPREAD, STEP = 5, 4  # deg: how far a try strays from the aim, and how far each arrow moves the aim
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
that with a random wobble of {SPREAD} degrees, about 2 cm at the jaw's tip. It starts about 10 cm from your spot. A try scores
100, less 0.2 for each degree it is off, so about 95 at first. After {TRIES} tries it works out an arrow and moves its aim {STEP}
degrees along it. "plain" uses the scores as they are, "centred" takes the average of the {TRIES} off first.""")
    bets = [lab.bet(f"Of plain's {ARROWS} arrows, how many point toward the spot rather than away from it?", "arrows", 8),
            lab.bet("How far from the spot does plain end?", "cm", 6),
            lab.bet("And centred?", "cm", 2),
            lab.bet("Take 200 points off every score, so every try is a punishment. How far from the spot does plain end?", "cm", 20),
            lab.bet(f"Instead, give plain 500 tries for each arrow. How many of its {ARROWS} arrows point toward the spot?", "arrows", 9)]

    lab.on()
    spot = lab.teach("Lead the gripper to a secret spot in the air, in front of the arm and 20 to 25 cm over the desk. Hold it there.\n"
                     "   Only the shoulder is loose.", [25, -46, *HOLD], limp=kit.ARM[:2])[:2]
    spot = np.clip(spot, [-40, -60], [40, -40])  # leaves room around it
    start = spot - [20, 15]  # higher, and to the arm's left
    pose = lambda a: [*np.clip(a, [-80, -90], [80, -25]), *HOLD]  # the tip stays 12 cm over the desk or more: over the cup
    tip = lambda a: lab.tip(pose(a))
    cm = lambda a, b: np.linalg.norm(tip(a) - tip(b)) / 10
    judge = lambda q: 100 - np.linalg.norm(q - spot, axis=-1) / 5
    lab.hold()
    lab.go(pose(spot))
    lab.view.dots("the spot", tip(spot), (0, 184, 148))
    lab.view.box("cup", *tip(spot)[:2], 80, 80, 100)
    lab.ready("It holds by itself now: let go. Stand the cup right under the jaw's tip. That marks the spot, for your eyes only.\n"
              "   Then press Enter and watch: it stops at its aim, makes five quick tries around it, and moves its aim along the arrow.")

    def visit(t):  # the arm makes one try, and its joints say where it ended up
        lab.go(pose(t))
        lab.wait(.15)
        return lab.q()[:2]

    got = []
    for name, arrow_from, color in (("plain", plain, (37, 125, 224)), ("centred", centred, (244, 114, 48))):
        lab.go(pose(start))
        lab.say(f"\n{name}\n   the five scores                  arrow misses the spot by   the middle of the five by   the aim is now")
        aims, hits, luck = [start], 0, np.random.default_rng(lab.args.seed)  # the same luck for both. --seed 1 deals another
        for aim, tries, scores in learn(arrow_from, lambda tries: judge(np.array([visit(t) for t in tries])), start, luck):
            lab.view.dots("tries", [tip(t) for t in tries], color, 5)
            lab.go(pose(aim))
            lab.wait(.5)
            off, off_middle = [angle(aim - aims[-1], way - aims[-1]) for way in (spot, tries.mean(0))]
            lab.say("   " + "  ".join(f"{s:4.1f}" for s in scores) + f"{off:24.0f} deg{off_middle:23.0f} deg{cm(aim, spot):11.1f} cm from the spot")
            hits += off < 90
            aims.append(aim)
            lab.view.line(name, [tip(a) for a in aims], color, 3)
        got += [hits, round(cm(aim, spot), 1)]
        x, y, up = (tip(aim) - tip(spot)) / 10
        lab.ready(f"{name} thinks the spot is here, {np.hypot(x, y):.0f} cm to the side of your cup and {abs(up):.0f} cm too {'high' if up > 0 else 'low'}.")

    lab.say("\nWas that just luck? The same again without the arm, a thousand times each (50 for the one with 20,000 tries).")
    rng, rows = np.random.default_rng(lab.args.seed), []
    for name, arrow_from, less, n in (("plain", plain, 0, TRIES), ("plain, 200 off every score", plain, 200, TRIES),
                                      ("plain, 100 off every score", plain, 100, TRIES), ("plain, 500 tries for each arrow", plain, 0, 500),
                                      ("plain, 20,000 tries for each arrow", plain, 0, 20000), ("centred", centred, 0, TRIES)):
        many = np.array([[start] + [aim for aim, *_ in learn(arrow_from, lambda tries: judge(tries) - less, start, rng, n)]
                         for _ in range(1000 if n < 1000 else 50)])
        hits, ends = angle(np.diff(many, axis=1), spot - many[:, :-1]) < 90, np.array([cm(aims[-1], spot) for aims in many])
        rows.append((name, f"{hits.mean() * ARROWS:.1f}", f"{np.median(ends):.1f}", f"{np.mean(ends < 4):.0%}"))
    lab.reveal(rows, ("", "arrows toward it", "ends, cm away", "within 4 cm"))
    lab.reveal(zip(("plain, arrows toward the spot", "plain ends, cm away", "centred ends, cm away", "plain, 200 off every score, ends",
                    "plain, 500 tries for each arrow, arrows toward"), bets, (got[0], got[1], got[3], rows[1][2], rows[3][1])))
    lab.say("""
What happened
  Plain       With scores near 95, every try pulls the aim toward itself, a bad one nearly as hard as a good one. So the
              arrow points at the middle of the five, wherever they landed. For your spot that's a coin flip.
  Centred     Good tries pull and bad ones push (15:23), so where the five landed cancels out. Compare the two top rows:
              the same five tries, and one subtraction turned the arrow.
  200 off     Now all five push, and the arrow points away from their middle. Still a coin flip. What hurts is how far
              the scores sit from zero: 95 and -105 hurt the same, -5 (100 off) hurts less, around 0 least of all.
  500 tries   Plain's arrow is right on average (21:01), so more tries help, but slowly. Even 20,000 for each arrow don't
              quite match centred's five, and at this arm's pace that is about 3 hours an arrow.""")

    lab.ready("Now you are the score. Think of a new place for the jaw's tip, a hand's width higher or to one side, and tell\n"
              "   nobody. After each of 30 tries type 0 to 9: where it is now is a 3, colder is less, right there a 9.")
    wish, eye = spot - [18, 10], np.random.default_rng(lab.args.seed)  # the simulated you, who misjudges by a point or so
    liked = lambda q: float(lab.ask("0 to 9:", round(np.clip(9 - np.linalg.norm(q - wish) / 3.4 + eye.normal(), 0, 9)), list("0123456789")))
    for k, (aim, *_) in enumerate(learn(centred, lambda tries: np.array([liked(visit(t)) for t in tries]), aim, eye, arrows=6), 1):
        lab.go(pose(aim))
        lab.say(f"   Arrow {k} of 6. This is its new aim.")
        lab.wait(.5)
    left = lab.ask("Roughly how many cm is the jaw's tip from your place now?", f"{cm(lab.q()[:2], wish):.1f}").rstrip(" cm")
    lab.say(f"   {left} cm off, and all it had was your 30 numbers. Nobody can differentiate you, and nobody had to: the arm only\n"
            "   differentiates its own log pi, and your number multiplies it (10:47).")

    lab.quiz(
        ("All five tries score exactly 95. What does each learner do next?",
         "Centred stays put: every weight is zero. Plain steps anyway, toward the middle of its five tries.", "19:59"),
        ("Would a much smaller step have saved plain?",
         "Yes, by averaging many arrows into one, but it needs about 100,000 tries to get within 4 cm. Centred took 50.", "14:22"),
        ("The arm now starts somewhere new each time, and some starts are harder than others. What should come off the score?",
         "What it usually gets from there, V(s). The rest is the advantage: better or worse than usual.", "23:06"),
        ("Why can't the next arrow use the last five tries again?",
         "The formula averages over tries from the current aim. Old ones need reweighting: importance sampling.", "24:40"))


def learn(arrow_from, score, aim, rng, n=TRIES, arrows=ARROWS):
    """One learner's life, an arrow at a time: n tries around its aim, their scores, an arrow, a step along it."""
    for _ in range(arrows):
        tries = aim + SPREAD * rng.standard_normal((n, 2))
        scores = score(tries)
        arrow = arrow_from(tries, aim, scores.copy())
        aim = step(aim, arrow) if arrow.any() else aim  # a zero arrow goes nowhere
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
