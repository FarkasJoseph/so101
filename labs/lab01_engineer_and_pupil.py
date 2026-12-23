"""Lab 1. The engineer and the pupil                    after lecture 1, Introduction to Robot Learning

Two brains share one arm and one pen. The engineer knows the arm's exact geometry. The pupil knows nothing: you show it
five crosses by hand. Then they poke the same targets, and you find out what learning gets you and what it doesn't.

You need    paper, tape, a ruler, a felt-tip pen. About 20 minutes
You write   features() and fit(), 4 lines
The idea    D = {(x, y)}, learn f(x) = y, and what "i.i.d." promises (54:59)
"""
import numpy as np
from scipy.optimize import least_squares

import kit

CROSSES = {"near left": (160, 50), "near right": (160, -50), "far left": (260, 50), "far right": (260, -50), "centre": (210, 0)}
INSIDE = {"A": (185, -20), "B": (235, 25)}
OUTSIDE = {"C": (190, 115), "D": (250, -110)}
SLIDE = 40  # mm


# ---- your part -------------------------------------------------------------------------------------------------------

def features(p):
    """What the pupil sees of a point p = (x, y) mm on the paper: an array of 5 numbers. With u = (x - 210) / 50 and
    v = y / 50, use 1, u, v, u * v and u * u."""
    raise NotImplementedError


def fit(X, Y):
    """The pupil's whole education. X: the 5 taught points (5, 2). Y: the 3 joint angles you showed it at each (5, 3).
    Return the weights W (5, 3) for which features(x) @ W is nearest y, by least squares (np.linalg.lstsq)."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global features, fit
    X = np.array(list(CROSSES.values()), float)
    features = lab.yours(features, worked_features, ((185, -20),), ((300, 90),))
    fit = lab.yours(fit, worked_fit, (X, np.arange(15.).reshape(5, 3) ** 1.5))

    lab.ready("Tape the sheet down sideways (long side towards the arm), its centre 210 mm in front of the shoulder's turning axis.\n"
              "   Rule 5 crosses on it: the centre, and the corners of a 100 mm square around it.\n"
              "   Then 4 dots, x ahead and y left, in mm from the axis:  " + "   ".join(f"{k} {p}" for k, p in (INSIDE | OUTSIDE).items()) + "\n"
              "   Tape the pen into the closed gripper so it sticks out about 35 mm. It needn't be straight: nobody's tool is.")
    pen = lab.measure("How far does the pen stick out past the jaw's tip", 35)

    lab.say("\nThe engineer gets that number and the arm's geometry. The pupil gets five touches. Both poke A and B, inside the\n"
            f"square of crosses, and C and D, outside it. Then the paper slides {SLIDE} mm and nobody tells them.")
    bets = [[lab.bet(f"Average miss of the {who}, {where}?", "mm", g) for who, g in (("engineer", 8), ("pupil", h))]
            for where, h in (("inside the square", 4), ("outside it", 20), (f"inside, once the paper has slid {SLIDE} mm", 40))]

    lab.on()
    wrist = down(lab, pen)
    lab.go(wrist)
    lab.say("\nTeach the pupil. The wrist stays stiff, so every point has just one answer.")
    taught = np.array([lab.teach(f"Rest the pen on the {name} cross, and hold it there.", lambda bus, p=p: bus.reach([*p, 1], wrist), limp=kit.ARM[:3])[:3]
                       for name, p in CROSSES.items()])
    W = fit(X, taught)
    lab.hold()
    lab.ready("Let go of the arm: it holds itself up now, and is about to move.", "Enter, and it moves.")
    lab.on()

    brains = {"engineer": lambda p: engineer(lab, p, pen, wrist), "pupil": lambda p: np.r_[features(p) @ W, wrist[3:]]}
    slid = np.zeros(2)  # how far the paper has moved, which only the simulator needs to know

    def poke(targets, told=np.zeros(2)):
        """Every brain at every target: the average miss of each, in mm. told: what the brains know of the slide."""
        misses = {who: [] for who in brains}
        for name, p in targets.items():
            for who, brain in brains.items():
                lab.press(brain(np.add(p, told)))
                misses[who].append(lab.measure(f"{who:8s} at {name}: how far is the new dot from it",
                                               lambda bus, p=p: np.linalg.norm(bus.dot() - p - slid)))
        return [np.mean(m).round(1) for m in misses.values()]

    lab.view.dots("crosses", [[*p, 1] for p in CROSSES.values()], (40, 110, 220))
    lab.view.dots("targets", [[*p, 1] for p in (INSIDE | OUTSIDE).values()])
    got = [poke(INSIDE), poke(OUTSIDE)]
    lab.ready(f"Slide the sheet {SLIDE} mm to the arm's left and tape it down again. Tell nobody.")
    slid = np.array([0, SLIDE])
    got.append(poke(INSIDE))

    lab.say("\nNow both get one look at the world: you put the pen on the centre cross, once.")
    q = lab.teach("Rest the pen on the centre cross.", lambda bus: bus.reach([210, SLIDE, 1], wrist), limp=kit.ARM[:3])
    told = (lab.kin.fk(q)[0] - lab.kin.fk(np.r_[taught[4], wrist[3:]])[0])[:2]
    lab.say(f"   That is ({told[0]:.0f}, {told[1]:.0f}) mm from where it was. Both add it to every target.")
    lab.hold()
    lab.ready("Let go again.", "Enter, and it moves.")
    lab.on()
    after = poke(INSIDE, told)

    names = ("inside", "outside", "inside, paper slid")
    lab.reveal([(f"{who}, {where}, mm", bets[i][j], got[i][j]) for i, where in enumerate(names) for j, who in enumerate(brains)]
               + [(f"{who}, after one look", "", after[j]) for j, who in enumerate(brains)])
    lab.say("""
What happened
  Inside      The pupil's five examples already contain this arm's bent zeros and your crooked pen. The engineer's maths
              doesn't, and is wrong by about the same amount everywhere.
  Outside     Now the pupil is worse, though it fits its five examples perfectly. They say nothing about how the arm bends
              out there. i.i.d. ties the test error to the training error only for points from the same place.
  Paper slid  Both miss by the slide. Learning replaced the programming, not the sensing: neither brain ever looked.""")
    lab.quiz(
        ("Five more crosses in the same square, or five outside it: which helps at C and D?",
         "The ones outside. More of the same data only sharpens what it can already do.", "55:30"),
        ("Will 2,000 more demonstrations fix the slid paper?",
         "No. Nothing in the pupil's input says where the paper is. It needs an observation of it, and examples where it moves.", "56:00"),
        ("In 2007 the PR1 tidied a living room. What was choosing its actions, and why is that good news?",
         "A person, by remote control. So the body could already do it, and only the brain was missing.", "41:09"),
        ("A policy trained by imitation now runs on the arm. Is what it sees there i.i.d. with its training data?",
         "No. Its own actions decide what it sees next, so a small mistake takes it somewhere nobody demonstrated.", "56:31"))


def down(lab, pen):
    """The pose with the pen's point 30 mm over the centre cross, pointing nearly straight down."""
    return lab.pose(210, 0, 30 + pen, 75)


def engineer(lab, p, pen, wrist):
    """Inverse kinematics with the wrist kept as it is: the 3 joints that put the pen's point on the paper at p."""
    def off(x):
        tip, along = lab.kin.fk(np.r_[x, wrist[3:]])
        return tip + pen * along - [*p, 0]
    return np.r_[least_squares(off, wrist[:3]).x, wrist[3:]]


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_features(p):
    u, v = (p[0] - 210) / 50, p[1] / 50
    return np.array([1, u, v, u * v, u * u])


def worked_fit(X, Y):
    return np.linalg.lstsq(np.stack([features(x) for x in X]), Y, rcond=None)[0]


if __name__ == "__main__":
    with kit.Lab(__doc__, pen=(35, 5, -4)) as lab:
        main(lab)
