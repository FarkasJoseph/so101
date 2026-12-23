"""Lab 4. A minute of fidgeting                       after lecture 4, Reinforcement Learning I

Your arm fidgets on a strip of paper for a minute, with nothing in mind. It is paid for every mm it drags the paper to its
right, and from that one minute it learns to do so on purpose, three times over, with a single number changed in between.
You say what each of the three will do.

You need    two sheets of paper, tape, a rubber band, a 30 cm ruler. About 20 minutes
You write   learn(), 6 lines
The idea    the Q-learning update (25:34), whose moves it can learn from (28:07), and what gamma does (10:48)
"""
import numpy as np

import kit

SPOTS = (48, 16, -16, -48)  # four places for the tip, from left to right: mm to the arm's left, all 230 mm ahead
MOVES, SIGNS = ("right", "left", "up", "down"), "><^v"
RUN = 19  # moves each table gets
PUSH, LIFT = 1.5, 6  # deg of shoulder: past the touch, for about 2 N, and back from it, for about 22 mm
STICK = .7  # deg: the shoulder's gearbox stops about this short of its goal, so a sideways move aims past it


# ---- your part -------------------------------------------------------------------------------------------------------

def learn(log, gamma, order):
    """Q-learning on a table. log: every move it made, as a row (s, a, r, s2): in state s (0 to 7) it made move a (0 to 3),
    was paid r, and found itself in state s2. order: the numbers of the rows to learn from, one after another. There are
    thousands, so every row comes up many times (the lecture's replay, 34:46). Start with Q all zeros, 8 states by 4 moves.
    For each row, move Q[s, a] 0.3 of the way to its target (26:04). The target is made of r, gamma, and what Q says about
    s2 so far. Return Q (8, 4)."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global learn
    tiny = [(0, 0, 10., 1), (1, 1, 20., 2), (1, 0, -10., 0), (2, 2, 0., 1)]
    learn = lab.yours(learn, worked_learn, (tiny[:2], .5, [1, 0]), (tiny, .5, [1, 0, 2, 3, 1, 0, 3]))

    lab.view.show(lab.start)
    lab.view.line("start", [[x, y, 2] for x, y in ((122, -160), (338, -160), (338, 398), (122, 398), (122, -160))], (230, 70, 60), 3)
    lab.view.box("ruler", 96, -310, 28, 300, 2, (225, 195, 120))
    lab.view.label("right", "the arm's right", [96, -270, 2])
    lab.view.dots("spots", [[230, y, 6] for y in SPOTS], size=6)
    strip = np.zeros(3)  # how far the paper has moved, which only the simulator needs to know
    if lab.sim:
        carry(lab, strip)
    lab.ready("Tape two sheets of paper end to end, short sides together. Lay the strip across in front of the arm, as on the page:\n"
              "   near edge 120 mm from the shoulder's turning axis, right-hand end 160 mm to the arm's right (as seen from behind it).\n"
              "   Tape down the ruler beside the near edge, a finger's width away so that the paper can't catch on it. Its zero is level\n"
              "   with the strip's right-hand end, and it runs on to the right. Clear half a metre of desk either side of the arm.\n"
              "   Shut the gripper and wind a rubber band round the very end of the jaws, so that rubber meets the paper first. Try it:\n"
              "   drag the tip along by hand while the arm is limp, and the paper should come with it. If it won't, tape an eraser to the\n"
              "   jaws instead, sticking out a few mm.")
    lab.say(f"""
The tip has four spots, 32 mm apart in a row (the red dots on the page), and is pressed on the paper or lifted off it: 8
states. It has 4 moves: a spot right >, a spot left <, up ^ and down v. Where it can't go further, it stays. A move is paid
the mm that the pressed tip went right, by the arm's own joints, and minus the mm it went left. The rest pays 0.

First 80 fidgets: each time, the move it has tried least from where it is. They all go in a log. From that one log your
learn() makes three tables, with gamma 0, 0.5 and 0.95. The arm follows each for {RUN} moves, starting pressed on the
left-hand spot: always the move with the highest Q, and in a tie the first of > < ^ v.""")
    bets = {g: lab.bet(f"Gamma {g}: how far right does the paper go?", "mm", far) for g, far in ((0, 0), (.5, 288), (.95, 288))}
    busy = lab.bet("Which of the three lifts off the paper most often?", "0, 0.5 or 0.95", .95)

    lab.on()
    lab.grip(0)
    lab.say("\nIt pokes the paper at each spot, to feel how high it lies. Then it fidgets. Green is paid, red is fined.")
    # the wrist turns back as the shoulder turns (1.15 times as much, since the jaws lean), or the paper would turn with the arm
    aims = [lab.pose(230, y, 0, 60, near=lab.start - [0, 0, 0, 0, 1.15 * np.degrees(np.arctan(y / 230))]) for y in SPOTS]
    touch = np.array([lab.press(q) for q in aims])
    poses = np.r_[touch + [0, PUSH, 0, 0, 0], touch - [0, LIFT, 0, 0, 0]]  # states 0 to 3 pressed, 4 to 7 lifted

    def act(choose, s, n, pays=1):
        """n moves from state s, each picked by choose(s). Going right pays, or left if pays is -1. Returns their log and signs."""
        for q in poses[s % 4 + 4], poses[s]:
            lab.go(q, low=-30)  # a pressed goal is under the desk: that is the push
        log, signs = [], ""
        print("   ", end="")
        for _ in range(n):
            a, y = int(choose(s)), lab.tip()[1]
            s2 = after(s, a)
            lab.go(poses[s2] + [STICK * (s2 % 4 - s % 4), 0, 0, 0, 0], .2 if s2 == s else .6, low=-30)
            lab.wait(.15)
            mm = y - lab.tip()[1]
            r = pays * mm if s < 4 and s2 < 4 and abs(mm) > 5 else 0.  # under 5 mm is only the joints settling
            lamp, ink = {1: ("#1a9e6b", 92), 0: ("#8a8f98", 90), -1: ("#c43d3d", 91)}[np.sign(r)]
            lab.view.light(lamp, f"{MOVES[a]}, paid {r:.0f}")
            print(f"\033[{ink}m{SIGNS[a]}\033[0m", end="", flush=True)
            log.append((s, a, r, s2))
            signs += SIGNS[a]
            s = s2
        print(f"   paid {sum(r for _, _, r, _ in log):.0f} mm")
        lab.go(poses[s % 4 + 4], low=-30)
        return log, signs

    def follow(Q, s, text, pays=1):
        """RUN moves from state s, always the best one by the table Q. Returns their signs, and what the ruler says after them."""
        lab.say("   The best move in each state, and its Q. Trace the run with a finger:")
        for name, rows in ("lifted", Q[4:]), ("pressed", Q[:4]):
            lab.say(f"      {name:7s}" + "".join(f"{SIGNS[q.argmax()]:>5s}{q.max():4.0f}" for q in rows))
        for i, q in enumerate(Q):
            lab.view.label(f"state {i}", f"{MOVES[q.argmax()]} {q.max():.0f}", [230, SPOTS[i % 4], 5 + 50 * (i // 4)])
        lab.ready(text, "Enter to start.")
        _, signs = act(lambda s: Q[s].argmax(), s, RUN, pays)
        return signs, round(lab.measure("Where on the ruler is the strip's right-hand end (short of zero is minus)", lambda bus: -strip[1]))

    rng, tried = np.random.default_rng(lab.args.seed), np.zeros((8, 4))

    def fidget(s):
        a = np.argmin(tried[s] + rng.random(4) / 2)
        tried[s, a] += 1
        return a

    log, fidgets = act(fidget, 7, 80)  # it starts lifted, over the right-hand spot
    order, runs = rng.integers(len(log), size=20000), {}
    for g in bets:
        lab.say(f"\ngamma {g}")
        Q = learn(log, g, order)
        strip[:] = 0
        runs[g] = follow(Q, 0, "Slide the strip back to zero. Then hands off, and count the lifts.")

    lab.say("\nOne more table from the same 80 fidgets, again with gamma 0.95, but now every payment in the log changes its sign. The\n"
            "strip stays where it is, and the arm starts pressed on the right-hand spot.")
    home = lab.bet(f"Where on the ruler is the strip's right-hand end {RUN} moves later?", "mm", 0)
    _, back = follow(learn([(s, a, -r, s2) for s, a, r, s2 in log], .95, order), 3, "Leave the strip where it is. Hands off.", -1)

    lifts = {g: signs.count("^") for g, (signs, _) in runs.items()}
    lab.reveal([(f"gamma {g:<4}  {signs}  mm right", bets[g], ruler) for g, (signs, ruler) in runs.items()]
               + [("the gamma that lifts off most", busy, max(lifts, key=lifts.get)), ("the pay flipped, mm right", home, back)])
    n = runs[.95][0].count("<") // max(1, lifts[.95])  # how many spots it goes back at a time
    stroke = "^" + n * "<" + "v" + n * ">"
    worth = {g: sum(g ** i for i in range(n + 2, 2 * n + 2)) for g in (.5, .95)}  # what its n pulls count for, all together
    lab.say(f"""
What happened
  gamma 0     Only the next payment counts. On the right-hand spot right, up and down all pay 0, so it took the first of
              them, {RUN - 3} times over. Lifting off pays later, and to this one later is worth nothing.
  gamma 0.5   Each move of waiting halves the pay. From the right-hand spot the nearest pull is 3 unpaid moves away, ^<v,
              and counts 1/8. Going back for {n} in a row takes {n + 2}, {stroke[:n + 2]}, and together they count {worth[.5]:.2f}. Short strokes win.
  gamma 0.95  The same two count {.95 ** 3:.2f} and {worth[.95]:.2f}. Waiting is cheap, and {n} pulls in {2 * n + 2} moves beat 1 in 4. All three tables
              were fully trained. Gamma set how long each would work unpaid.
  The log     Look for {stroke} in the fidgets at the top. It {"came up by chance" if stroke in fidgets else "isn't there"}. Learning put that stroke together out of
              single moves, and the way home as well, once that was what paid.
  The pay     It was paid by its own joints, not by your ruler. When the rubber slips, it is just as pleased.""")
    lab.quiz(
        (f"Lifting off never paid a mm, yet at gamma 0.95 its Q on the right-hand spot was {Q[3, 2]:.0f}. Where did that come from?",
         "From the best move after it, and that one's from the next: the pay of the pulls, handed back move by move.", "16:55"),
        ("Swap the max in learn() for the Q of the move that really came next in the log. What is that called, and what does it score?",
         "SARSA. It scores the fidgeting: what a move is worth if you go on fidgeting afterwards.", "29:40"),
        ("The lecture says the moves can come from anyone, even a random agent. What must be among them?",
         "Every move that matters, where it matters. Had it never lifted off, no gamma could have taught it to.", "28:38 and 51:15"),
        ("Say learn() gave V, one number for each state, in place of Q. What would the arm need before it could choose a move?",
         "A model: where each move leads and what it pays, to look one move ahead. Q has that folded in.", "22:00"))


def after(s, a):
    """The state that move a leads to from state s. It drives the arm. learn() never sees it, only the log."""
    spot, lifted = s % 4, s - s % 4
    return (min(spot + 1, 3) + lifted, max(spot - 1, 0) + lifted, spot + 4, spot)[a]


def carry(lab, strip):
    """The simulator has no paper. This makes its desk as slippery as paper on a desk, and has an imaginary strip go along
    with the tip while that is down, as if rubber never slipped on paper."""
    desk, was = lab.bus.m.geom("desk"), lab.bus.tip()
    desk.priority, desk.friction[0] = 1, .3

    def watch(bus):
        nonlocal was
        tip = bus.tip()
        if tip[2] < 3:
            strip[:] += tip - was
        lab.view.box("strip", 230 + strip[0], 119 + strip[1], 216, 558, 1, (250, 238, 205))
        was = tip
    lab.bus.watch = watch
    watch(lab.bus)


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_learn(log, gamma, order):
    Q = np.zeros((8, 4))
    for i in order:
        s, a, r, s2 = log[i]
        target = r + gamma * Q[s2].max()
        Q[s, a] += .3 * (target - Q[s, a])
    return Q


if __name__ == "__main__":
    with kit.Lab(__doc__) as lab:
        main(lab)
