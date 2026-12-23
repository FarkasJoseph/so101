"""Lab 7. Knock three times                              after lecture 7, Sequence Modeling and Transformers

The arm's job is to knock on a box three times, then wave. Three brains learn it from the same demonstration, and all that
differs is what each one gets to see of its own past. Then they play in secret. You count the knocks and say which it was.

You need    a closed, empty cardboard box, 6 to 12 cm tall (a shoebox will do), and tape. About 20 minutes
You write   attend() and alone(), about 10 lines
The idea    what a policy has to remember (00:30), and attention as a soft lookup (07:36)
"""
from functools import partial

import numpy as np
from scipy.optimize import minimize

import kit

KNOCK, WAVE = 0, 1
DEMO = [KNOCK, KNOCK, KNOCK, WAVE]
BRAINS = "goldfish", "elephant", "clerk"
RUNS, MOST = 4, 12  # runs for each brain on the arm, and the most knocks in one
BOX = 230, 0, 120, 120, 80  # mm: x and y of its middle, width, depth, height. Yours can be another size
D = 4  # numbers in a vector
PLACES = np.random.default_rng(9).standard_normal((60, D))  # a fixed vector for each place in the row


# ---- your part -------------------------------------------------------------------------------------------------------

def attend(query, keys, values):
    """The soft lookup of the lecture (07:36). The newest action asks, with its query (d,). Each of the n actions it can see
    answers with a key and a value: the rows of keys (n, d) and values (n, d). Return what it hears back (d,): the average of
    the values, weighted by how well their keys match the query. A match is a dot product divided by sqrt(d), and a softmax
    turns the matches into weights: exp of each, over the sum of them all."""
    raise NotImplementedError


def alone(brain, dice):
    """A brain plays by itself. brain(history) gives the chance, 0 to 1, that a wave comes next, where history is the list of
    all it has done so far: 0 for a knock, 1 for a wave. It always starts with one knock. For each move after that there is a
    number in dice (n,): it waves if the chance is higher than the number, and knocks if not. It stops once it has waved, or
    when the dice run out. Return the history, from that first knock to the wave."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global attend, alone
    def a_quarter_for_each_move(history): return len(history) / 4  # stands in for a brain
    keys = np.array([[.5, 1, 0, 1], [1, 0, 2, 0], [0, -1, 1, 1]])
    values = np.c_[10 * np.eye(3), np.ones(3)]  # so the answer shows the three weights, and what they add up to
    attend = lab.yours(attend, worked_attend, (np.array([1., 0, -1, 2]), keys, values))
    alone = lab.yours(alone, worked_alone, (a_quarter_for_each_move, np.array([.3, .6, .8, .9, .1])), (a_quarter_for_each_move, np.array([.9, .8])))

    lab.say("""
Each brain learns from one demonstration: knock, knock, knock, wave. It learns to say how likely a wave is next, given what it
can see of the moves so far. Then it plays alone: it says how likely, dice decide, and the move joins its past.

  goldfish   sees only the last thing it did
  elephant   sees everything it has done, through your attend()
  clerk      sees everything too, with a fixed vector added to each thing for its place: first, second, third (09:40)""")
    threes = [lab.bet(question, f"0 to {RUNS}", guess) for question, guess in (
        (f"The goldfish gets {RUNS} runs on the box. How many will have exactly three knocks?", 0), ("And the elephant's?", 4), ("And the clerk's?", 4))]
    average = lab.bet("Then each gets 10,000 more runs in software. How many knocks does the goldfish make in a run, on average?", "knocks", 6)
    no_dice = lab.bet("At the end we take the dice away, and the elephant always makes the likelier move. How many knocks before it waves?",
                      f"1 to {MOST}, where it gets cut off", 3)

    lab.say("\nKeep the box off the desk for now: the arm unfolds right through the spot where it will stand.")
    lab.on()
    lab.grip(0, 3)  # slowly: it may be wide open
    lid = lab.pose(BOX[0], 0, BOX[4], 60)  # a guess: it feels for the lid from 26 deg higher to 14 deg lower
    lab.go(lid - [0, 26, 0, 0, 0])
    lab.view.box("box", *BOX)
    lab.ready("Stand the box right under the jaw's tip and tape it down. Then hands off, and watch: the arm comes down until it\n"
              "   feels the lid, and then it gives the demonstration.", "Enter when it is taped down.")
    while (touch := lab.press(lid, lift=26, deeper=14)) is None:
        lab.ready("It felt nothing. Is the box right under the tip?", "Enter to try again.")
    hover = touch + lab.sag(touch) - [0, 6, 0, 0, 0]  # 2 cm over the lid
    bump = lambda n: np.sin(np.linspace(0, np.pi, n))[:, None] ** 2  # from 0 up to 1 and back, in n ticks of 1/50 s
    knock = hover + bump(40) * [0, 7.4, 0, 0, 0]  # aims 1.4 deg past the touch: about 3 N on a soft lid, 6 on a hard one
    side = np.sin(np.linspace(0, 4 * np.pi, 100))[:, None]  # from side to side, twice
    wave = hover + bump(100) * (side * [12, 0, 0, 0, 0] - [0, 15, 0, 35, 0])  # with the arm and the gripper lifted

    def act(moves):
        lab.wait(2)  # you have just pressed Enter, and need to look up
        for move in moves:
            lab.play(wave if move == WAVE else knock)

    lab.go(hover, lift=False)
    act(DEMO)
    minds = {who: learn(who) for who in BRAINS}
    brains = {who: partial(chance, minds[who], who) for who in BRAINS}
    rng = np.random.default_rng(lab.args.seed if lab.fast else None)  # when you play, new dice every time
    runs, named = {who: [] for who in BRAINS}, 0
    lab.ready(f"The brains have learned from that. Now {3 * RUNS} runs, {RUNS} from each brain, shuffled. Hands off, and count the knocks out loud.\n"
              "   After each one you name the brain. Two seconds later the next one starts.", "Enter to start.")
    for who in rng.permutation(BRAINS * RUNS):
        moves = alone(brains[who], rng.random(MOST - 1))
        act(moves)
        guess = lab.ask("Which brain was that, g, e or c?", "g", ("g", "e", "c"))
        named += who != "clerk" and guess == who[0]
        n = list(moves).count(KNOCK)
        lab.say(f"   {n} knock{'s' * (n > 1)}{'' if WAVE in moves else ', then we cut it off'}. It was the {who}.")
        runs[who].append(n)
    lab.say(f"\nYou got {named} of the {2 * RUNS} goldfish and elephants right. A coin would get about {RUNS}. Now 10,000 more runs each, in software.")
    many = {who: np.array([list(alone(brains[who], rng.random(60))).count(KNOCK) for _ in range(10000)]) for who in BRAINS}
    lab.reveal([(who, *runs[who], runs[who].count(3), bet, f"{np.mean(many[who] == 3):.0%}", f"{many[who].mean():.1f}") for who, bet in zip(BRAINS, threes)],
               ("knocks", *[f"run {k + 1}" for k in range(RUNS)], "exactly three", "you said", "in 10,000 runs", "average of those"))
    lab.say(f"\nThe goldfish knocks {many['goldfish'].mean():.1f} times on average. You said {average:g}.")

    likely = lab.bet("After its first knock, how likely did the elephant say a wave was?", "%", 0), lab.bet("And after its third?", "%", 100)
    says = {who: [round(100 * brains[who]([KNOCK] * n)) for n in (1, 2, 3)] for who in BRAINS}
    lab.reveal([(who, *says[who]) for who in BRAINS] + [("the elephant, you said", likely[0], "", likely[1])],
               ("how likely a wave is, %", "after 1 knock", "after 2", "after 3"))
    one, three = [recall(minds["elephant"], "elephant", [KNOCK] * n).round(2) for n in (1, 3)]
    lab.say(f"\nAfter one knock your attend() gave the elephant {one}. After three it gave {three}.\nWork out why before you go on.")

    lab.ready("No dice now. The elephant makes the likelier move every time. Hands off, and count.", "Enter to start.")
    moves = alone(brains["elephant"], np.full(MOST - 1, .5))  # every die .5: it waves only if that is the likelier move
    act(moves)
    lab.say(f"""   {len(moves)} knocks, then we cut it off. You said {no_dice:g}.

What happened
  goldfish   To it every knock looks the same, and in the demonstration one knock in three was followed by a wave: {says['goldfish'][0]}%.
  elephant   It saw every knock and says {says['elephant'][0]}% too, so telling it from the goldfish was luck. What attend() gives back is
             an average, with weights that add up to 1 (08:08), and the average of three equal knocks is one knock. So it
             can't see the order (09:09), and when everything looks alike it can't even see how many.
  clerk      The vector for its place makes each knock different, so the average changes every time. It can count to three.
  average    The first two learned one wave for every three knocks. So by the average, all three brains look perfect.
  no dice    A wave at {says['elephant'][0]}% is never the likelier move, so the elephant knocks for ever.""")
    lab.quiz(
        ("Swap the clerk's vectors for relative positions: a bias on each match, by how many moves ago it was. Can it still count?",
         "No. That changes the weights, and the average of things that look alike doesn't care about the weights.", "10:11"),
        ("Many language models put a start token in front of everything. Give the elephant one, but no positions. Can it count now?",
         "Yes. The average now mixes one start with n knocks, and the start's share of it shrinks with every knock.", "08:08"),
        ("Somebody makes the clerk knock a fourth time. What does it do next?",
         f"Nobody can say without trying: training had no fourth place. This one says {100 * brains['clerk']([KNOCK] * 4):.0f}% for a wave.", "09:40"),
        ("At 50 Hz a robot's next action token is nearly the same as its last. What does a model that predicts it learn from that?",
         "To repeat the last one. That is right nearly every time, and the job never gets done, like the elephant without dice.", "47:39"))


def recall(mind, who, history):
    """What a brain hears back when it attends to its past (D,). mind: all it has learned, 60 numbers."""
    mind = mind.reshape(-1, D)
    (Q, K, V), words = mind[:12].reshape(3, D, D), mind[12:14]
    x = words[history]  # a row for each thing it has done
    x = {"goldfish": x[-1:], "elephant": x, "clerk": x + PLACES[:len(x)]}[who]  # all that differs
    return attend(x[-1] @ Q, x @ K, x @ V)


def chance(mind, who, history):
    """How likely a brain says a wave is next, 0 to 1."""
    return 1 / (1 + np.exp(-recall(mind, who, history) @ mind[-D:]))


def learn(who):
    """Turns a brain's 60 numbers until the demonstration surprises it as little as they allow: the cross-entropy of each
    move, given the moves that really came before it (12:42)."""
    def loss(mind):
        p = [chance(mind, who, DEMO[:n]) for n in (1, 2, 3)]
        right = np.array([1 - p[0], 1 - p[1], p[2]])  # the chance it gave to what came next
        return -np.log(right + 1e-9).mean()
    return minimize(loss, .1 * np.random.default_rng(0).standard_normal(15 * D)).x


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_attend(query, keys, values):
    weights = np.exp(keys @ query / np.sqrt(len(query)))
    return weights / weights.sum() @ values


def worked_alone(brain, dice):
    history = [KNOCK]
    for d in dice:
        history.append(WAVE if brain(history) > d else KNOCK)
        if history[-1] == WAVE:
            break
    return history


if __name__ == "__main__":
    with kit.Lab(__doc__, boxes=[BOX]) as lab:
        main(lab)
