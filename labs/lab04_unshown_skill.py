"""Lab 4. A minute of fidgeting                       after lecture 4, Reinforcement Learning I

Your arm fidgets on a strip of paper for a minute, with nothing in mind. Then it learns from that one minute, three
times over, with a single number changed in between. You say what each of the three will do to the paper.

You need    two sheets of paper, tape, a rubber band, a ruler. About 20 minutes
You write   learn(), 6 lines
The idea    the Q-learning update (25:34), whose moves it can learn from (28:07), and what gamma does (10:48)
"""
import numpy as np

import kit

SPOTS = (48, 16, -16, -48)  # four places for the tip, from left to right: mm to the arm's left, all 230 mm ahead
MOVES = ("right", "left", "up", "down")
RUN = 19  # moves each table gets
PUSH, LIFT = 1.5, 6  # deg of shoulder: past the touch, for 2 to 3 N, and back from it, for about 25 mm
STICK = .7  # deg: the gearbox stops about this short of its goal, so a sideways move aims past it


# ---- your part -------------------------------------------------------------------------------------------------------

def learn(log, gamma, order):
    """Q-learning on a table. log: every move it made, as a row (s, a, r, s2): in state s (0 to 7) it made move a (0 to 3),
    was paid r, and found itself in state s2. order: the numbers of the rows to learn from, one after another. There are
    thousands, so every row comes up many times (the lecture's replay, 34:46). Start with Q all zeros, 8 states by 4 moves.
    For each row, take Q[s, a] 0.3 of the way to its target: what the move paid, plus gamma times the most that Q says it can
    get from s2. Return Q (8, 4)."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global learn
    tiny = [(0, 0, 10., 1), (1, 0, 20., 2), (1, 1, -10., 0), (2, 2, 0., 1)]
    learn = lab.yours(learn, worked_learn, (tiny, .5, [1, 0, 2, 3, 1, 0, 3]))

    lab.ready("Tape two sheets of paper end to end, short sides together. Lay the strip across in front of the arm, its near edge\n"
              "   125 mm from the shoulder's turning axis and its right-hand end 160 mm to the right. Right and left are the arm's\n"
              "   own here, as if you stood behind it. Put tape on the desk along that end: the start line. Clear half a metre of\n"
              "   desk on both sides, as the strip may travel.\n"
              "   Shut the gripper and wind a rubber band tightly round the very end of the jaws: rubber has to be what touches the\n"
              "   paper. Try it while the arm is limp: drag the tip along by hand, and the paper should come with it.")
    lab.say(f"""
The tip has four spots in a row, 32 mm apart, and is pressed on the paper or lifted off it: 8 states. It has 4 moves:
a spot to the right, a spot to the left, up, down. Past the end nothing happens. A move pays the mm that the pressed
tip went to the right by the arm's own joints, and minus the mm it went left. Up, down and through the air pay 0.

First 80 fidgets: each time, the move it has tried least from where it is. They all go in a log. From that one log
your learn() makes three tables, with gamma 0, 0.5 and 0.95. The arm follows each table for {RUN} moves, starting pressed
on the left-hand spot: always the move with the highest Q, and in a tie the first of right, left, up, down.""")
    bets = {}
    for g, far, lifts in (0, 0, 0), (.5, 250, 2), (.95, 250, 2):
        bets[g] = (lab.bet(f"Gamma {g}: how far right does the paper go?", "mm", far),
                   lab.bet(f"Gamma {g}: how many times does the tip lift off it?", guess=lifts))

    lab.on()
    lab.grip(0)
    strip = np.zeros(3)  # how far the paper has moved, which only the simulator needs to know
    if lab.sim:
        carry(lab, strip)
    lab.view.line("start line", [[120, -160, 2], [340, -160, 2]], (230, 70, 60), 4)
    touch = np.array([lab.press(lab.pose(230, y, 0, 60), deeper=8) for y in SPOTS])
    poses = np.r_[touch + [0, PUSH, 0, 0, 0], touch - [0, LIFT, 0, 0, 0]]  # states 0 to 3 pressed, 4 to 7 lifted
    pays = 1  # going right pays

    def act(choose, s, n):
        """n moves from state s, each picked by choose(s). Returns the log of them, and how far the paper has gone."""
        for q in poses[s % 4 + 4], poses[s]:
            lab.go(q, low=-30)  # a pressed goal is under the desk: that is the push
        log = []
        for _ in range(n):
            a, was = int(choose(s)), lab.tip()
            s2 = after(s, a)
            lab.go(poses[s2] + [STICK * (s2 % 4 - s % 4), 0, 0, 0, 0], .2 if s2 == s else .6, low=-30)
            lab.wait(.15)
            mm = was[1] - lab.tip()[1]
            r = pays * mm if s < 4 and s2 < 4 and abs(mm) > 5 else 0.  # under 5 mm is only the joints settling
            lab.view.light("#1a9e6b" if r > 0 else "#c43d3d" if r < 0 else "#8a8f98", f"{MOVES[a]}, paid {r:.0f}")
            log.append((s, a, r, s2))
            s = s2
        lab.go(poses[s % 4 + 4], low=-30)
        return log, round(lab.measure("How far right of the start line is the paper's end (left is minus)", lambda bus: -strip[1]))

    def follow(Q, s):
        """A run from state s by the table Q."""
        best = [MOVES[a] for a in Q.argmax(1)]
        lab.say("   The best move in each state, spots from left to right:")
        for name, words in ("lifted", best[4:]), ("pressed", best[:4]):
            lab.say(f"      {name:8s}" + "".join(f"{w:>7s}" for w in words))
        for i, w in enumerate(best):
            lab.view.label(f"state {i}", w, [230, SPOTS[i % 4], 5 + 50 * (i // 4)])
        return act(lambda s: Q[s].argmax(), s, RUN)

    rng, tried = np.random.default_rng(lab.args.seed), np.zeros((8, 4))

    def fidget(s):
        a = np.argmin(tried[s] + rng.random(4) / 2)
        tried[s, a] += 1
        return a

    lab.say("\nThe fidgeting")
    log, gone = act(fidget, 7, 80)
    rows, order = [("the fidgeting, mm right", "", gone)], rng.integers(len(log), size=20000)
    for g, (far, lifts) in bets.items():
        lab.ready("Slide the strip back to the start line.")
        strip[:] = 0
        lab.say(f"\ngamma {g}")
        Q = learn(log, g, order)
        run, gone = follow(Q, 0)
        did = [a for _, a, _, _ in run]
        rows += [(f"gamma {g}, mm right", far, gone), (f"gamma {g}, times it lifted off", lifts, did.count(2))]

    lab.ready("Leave the strip where it is. One more table from the same 80 fidgets, again with gamma 0.95, but first the sign\n"
              "   of every payment is flipped. The arm starts on the right-hand spot. Say what it will do.")
    pays = -1
    _, back = follow(learn([(s, a, -r, s2) for s, a, r, s2 in log], .95, order), 3)

    lab.reveal(rows + [("and with the pay flipped, mm right", "", back)])
    n = did.count(1) // max(1, did.count(2))  # spots back each time it lifted off, in the run with gamma 0.95
    streak = max(map(len, "".join("x" if a == Q[s].argmax() else " " for s, a, _, _ in log).split()))  # in the log
    lab.say(f"""
What happened
  gamma 0     It sees only what the next move pays. On the right-hand spot right, up and down all pay 0, a tie, so it
              took right, {RUN - 3} times over. Lifting off pays later, and at gamma 0 later is worth nothing.
  gamma 0.5   Each move of waiting halves the pay. From the right-hand spot the nearest pull is 3 unpaid moves away
              (up, left, down) and counts 1/8. The first of {n} in a row is {n + 2} away and counts 1/{2 ** (n + 2)}. It took the near one.
  gamma 0.95  The same two count {.95 ** 3:.2f} and {.95 ** (n + 2):.2f}. Waiting is cheap, and {n} pulls in {2 * n + 2} moves beat 1 in 4, so it went back
              {n} spots. All three tables were fully trained. Gamma set how long each would work unpaid.
  The log     The long stroke is {2 * n + 2} moves: up, {n} left, down, {n} right. The fidgeting never did more than {streak} of them in a
              row, so this is a skill nobody showed it. The way home was in the log too, once that was what paid.
  The pay     With gamma 0.95 the arm counted {sum(r for _, _, r, _ in run):.0f} mm and your ruler said {gone}. It's paid by its own joints: when the
              rubber slips, it is just as pleased.""")
    lab.quiz(
        ("Lifting off never paid a thing. Where did its value in the table come from?",
         "From the best move after it, and that one's from the next: a pull's pay, handed back move by move.", "16:55"),
        ("Swap the max in learn() for the move that really came next in the log. What is that called, and what does it score?",
         "SARSA. It scores the fidgeting: what a move is worth if you go on fidgeting afterwards.", "29:40"),
        ("The lecture says the moves can come from anyone, even a random agent. What must be among them?",
         "Every move that matters, where it matters. Had it never lifted off, no gamma could have taught it to.", "28:38"),
        ("Say learn() gave V, one number for each state, in place of Q. What would the arm need before it could choose a move?",
         "A model: where each move leads and what it pays, to look one move ahead. Q has that folded in.", "22:00"))


def after(s, a):
    """The state that move a leads to from state s. It drives the arm. learn() never sees it, only the log."""
    spot, lifted = s % 4, s - s % 4
    return (min(spot + 1, 3) + lifted, max(spot - 1, 0) + lifted, spot + 4, spot)[a]


def carry(lab, strip):
    """The simulator has no paper. This makes its desk as slippery as paper on a desk, and has an imaginary strip go along
    with the tip while that is pressed on it, as if rubber never slipped on paper."""
    desk, was, felt = lab.bus.m.geom("desk"), lab.bus.tip(), -1
    desk.priority, desk.friction[0] = 1, .3

    def watch(bus):
        nonlocal was, felt
        tip, felt = bus.tip(), bus.t if bus.touching() > .5 else felt
        if bus.t - felt < .1:  # the simulated jaw chatters, so a touch counts for a moment
            strip[:] += tip - was
            lab.view.box("strip", 230 + strip[0], 120 + strip[1], 210, 560, 1, (250, 250, 245))
        was = tip
    lab.bus.watch = watch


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
