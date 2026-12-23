"""Lab 10. The shell game                   after lecture 10, Embodied Reasoning and Test-time Scaling

Three cups, one coin, and you do the shuffling. Three brains have learned the game from the same shuffles. Two of them hear
a whole shuffle and name a place at once. The third goes along with it, one swap at a time, and keeps the arm over the cup
it believes in. The arm is all the memory it has. So you grab it, and change its mind.

You need    three paper cups that look the same (11 cm tall at most), a coin, tape, a pen. About 20 minutes
You write   follow() and thought(), about 8 lines
The idea    thoughts before the answer (05:13), editing them (09:49), learning with them and then leaving them out (22:37),
            and what one pass through a network can do (33:31)
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

import kit

PANS = np.array([-30, 0, 30])  # deg: what the shoulder reads over place A, B or C. In the code those are 0, 1 and 2
SWAPS = [0, 1], [1, 2], [0, 2]  # the two places whose cups trade, in swap 0, 1 and 2
CALLS = "A and B", "B and C", "A and C"


# ---- your part -------------------------------------------------------------------------------------------------------

def follow(place, swaps):
    """Turns an old game into thoughts to learn from (06:44). The coin starts at `place`, 0 to 2. swaps is a list of numbers:
    in swap s the cups at the two places SWAPS[s] trade places, and the coin goes along with its cup. Return a row for each
    swap, (n, 3): where the coin was, s, and where it is now. The third brain, the pointer, learns the last from the others."""
    raise NotImplementedError


def thought(net, pan, swap):
    """The pointer at work: one swap, one thought. net(place, swap) is what it learned: where that swap takes a coin that was
    at `place`. But nobody writes its last answer down for it. All it has is pan, what the shoulder reads at this moment, in
    degrees: never exact, and past A or C if you push it there. Return the place it should point at next, 0 to 2."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global follow, thought
    follow = lab.yours(follow, worked_follow, (0, [0, 1, 1]), (2, [0, 2, 2, 1, 0]))
    add = np.add  # stands in for a net: place + swap
    thought = lab.yours(thought, worked_thought, (add, -27.5, 1), (add, -4., 0), (add, 52., 0), (add, -50., 2))

    lab.say("""
A coin is under one of three cups, at A, B or C on the desk. Six times over, two of the cups trade places. That makes 2,187
possible games. Each brain is a small network that learns from 300 of them, until it gets those all right.

  blurter    hears where the coin starts and all six swaps, and says at once where it ends
  graduate   hears the same, but it went to school first (22:37). There it thought out loud: where the coin is after the
             first swap, then after the second, and so on. Then it learned to leave that out, and to say the end at once
  pointer    hears one swap at a time. It sees which place it points at, and points to where the coin should be now

Then they play the 1,887 games that nobody learned from. How many does each of them get right?""")
    bets = [lab.bet(question, "%, 0 to 100", guess) for question, guess in (
        ("The blurter?", 60), ("The graduate?", 90), ("The pointer?", 100),
        ("The pointer, if halfway through every game you push its arm over a wrong cup, and it plays on from there?", 33))]

    lab.say("\nThey are learning. Get your cups.")
    rng = np.random.default_rng(lab.args.seed)
    games = rng.permutation(np.indices([3] * 7).reshape(7, -1).T)  # every game there is: the start, then six swaps
    rows = np.array([follow(start, swaps) for start, *swaps in games.tolist()], int)
    places, ends = rows[:, :, 2], rows[:, -1, 2]  # where the coin is after each swap, and after the last
    heard = lambda k: np.c_[games, places[:, :k], np.full((len(games), 6 - k), 3)]  # with the first k thoughts. 3: none yet
    quiet, aloud = heard(0), heard(0)
    W, school = train(np.concatenate([heard(k)[:300] for k in range(6)]), places[:300].T.ravel())  # learns the next thought
    for k in range(7, 13):
        aloud[:, k] = school(aloud)  # the graduate while at school: it hears its own thoughts so far, and has the next
    _, blurter = train(quiet[:300], ends[:300])
    _, graduate = train(quiet[:300], ends[:300], W)  # the same lesson, after school
    lessons = np.unique(rows[:300].reshape(-1, 3), axis=0)  # 1,800 of them, but only nine that differ
    pointer = train(lessons[:, :2], lessons[:, 2])[1](lessons[:, :2]).reshape(3, 3)  # [place, swap]: all it can ever think

    def alone(place, swaps):
        """Where the pointer ends without the arm, in every game at once: from these places, through these swaps."""
        for s in swaps.T:
            place = pointer[place, s]
        return place

    right = lambda answers: round(100 * np.mean((answers == ends)[300:]))  # % of the new games
    blurted, spoken, silent = right(blurter(quiet)), right(aloud[:, -1]), right(graduate(quiet))
    pointed = right(alone(games[:, 0], games[:, 1:]))
    pushed = right(alone((places[:, 2] + rng.integers(1, 3, len(games))) % 3, games[:, 4:]))  # after three swaps, to a wrong cup

    luck = np.random.default_rng(lab.args.seed if lab.fast else None)  # when you play, new shuffles every time
    varied = np.diff(games[:, 1:]).all(1)  # never one swap twice running
    pick = lambda coin, among=True: luck.choice(np.flatnonzero(varied & among & (games[:, 0] == coin)))  # a game that starts there
    hover = lab.pose(245, 0, 180, 45)  # the jaw's tip 7 cm over the tallest cup
    at = lambda: "ABC"[np.argmin(np.abs(PANS - lab.q()[0]))]  # the place that the arm is over now
    calls = lambda moves: ", ".join(CALLS[s] for s in moves[:, 1])
    where = lambda question, sim: "ABCabc".index(lab.ask(f"{question} A, B or C?", "ABC"[sim], list("ABCabc"))) % 3  # 0 to 2

    def point(place):
        """The arm goes over a place and nods."""
        q = np.r_[PANS[place], hover[1:]]
        lab.go(q, .6 + abs(q[0] - lab.q()[0]) / 60)
        lab.play(q + lab.sag(q) - np.outer(np.sin(np.linspace(0, np.pi, 30)) ** 2, [0, 0, 0, 12, 0]))

    def shuffle(moves):
        """You make these swaps, rows of follow(), and after each the pointer has a thought."""
        for was, s, _ in moves:
            lab.view.light("#257de0", CALLS[s])
            slide(lab, was, SWAPS[s])
            lab.ready(f"Swap {CALLS[s]}.", "Hands off, then Enter.")
            lab.view.light("#b8c0cc")
            here, pan = at(), lab.q()[0]
            place = int(thought(lambda place, swap: pointer[int(place), swap], pan, s))
            point(place)
            lab.say(f"   The shoulder read {round(pan):+} deg, so it was at {here}. Now it points at {'ABC'[place]}.")

    lab.on()
    lab.grip(0, 3)  # slowly: it may be wide open
    lab.go(hover)
    slide(lab)
    for p, letter in enumerate("ABC"):
        point(p)
        lab.view.label(letter, letter, lab.tip() * [1.3, 1.3, 0])
        lab.ready(f"The jaw's tip is over place {letter}. Stand a cup there, upside down, with a bit of tape in front that says {letter}.")

    coin = where("Hide the coin under one of the cups. Which?", luck.integers(3))
    slide(lab, coin)
    game = pick(coin, (blurter(quiet) != ends) & (graduate(quiet) != ends))
    you = where(f"The shuffle will be {calls(rows[game])}.\n   You are the fourth brain. Read that once, don't work it out, "
                "and blurt: where will the coin end?", luck.integers(3))
    for who, brain in ("blurter", blurter), ("graduate", graduate):
        place = brain(quiet)[game]
        lab.view.light("#257de0", who)
        point(place)
        lab.say(f"   The {who} heard it once too, and says {'ABC'[place]}.")
        lab.wait(1.5)
    lab.say("\nNow the pointer. It starts where the coin is. Slide the cups round each other, two by two, as the calls come.")
    point(coin)
    shuffle(rows[game])
    lab.ready(f"The pointer says {at()}, and you said {'ABC'[you]}. Lift the cup it points at.\n"
              "   If the coin isn't there, one of your swaps went astray.", "Enter when you have looked.")
    lab.say("\nThis is a shell game, so the house picked that shuffle: one that the first two both get wrong. All 1,887:")
    lab.reveal([("blurter, % right", bets[0], blurted), ("graduate, while it still thought out loud", "", spoken),
                ("graduate, now", bets[1], silent), ("pointer", bets[2], pointed)])

    coin = ends[game]
    moves = rows[pick(coin)][:3]
    lab.ready(f"The game goes on. Put the coin back under the cup at {'ABC'[coin]}.")
    lab.say("\nNow change the pointer's mind. Only the arm's base goes loose, so nothing falls.")
    wrong = [PANS[coin - luck.integers(1, 3)] + luck.normal(0, 5), *hover[1:]]  # where the simulated you takes it
    while at() == "ABC"[coin]:
        lab.teach("Push the gripper sideways until it is over a wrong cup. Then let go.", wrong, limp=["shoulder_pan"])
        lab.hold()
    guess = where(f"It is over {at()} now, and the coin is at {'ABC'[coin]}. Three more swaps: {calls(moves)}.\n"
                  "   It will get all of them right. Where will the arm end?", moves[2, 2])
    shuffle(moves)
    lab.ready(f"It ended at {at()}, and you said {'ABC'[guess]}. The coin should be at {'ABC'[moves[2, 2]]}. Lift that cup.\n"
              "   Then take all three away: when the lab is over, the arm goes limp.", "Enter when you have looked.")
    lab.reveal([("the pointer, pushed over a wrong cup in all 1,887, % right", bets[3], pushed)])

    lab.say(f"""
What happened
  blurter    Knows its 300 games by heart and gets {blurted}% of the rest. Luck gets 33. Change any one swap and the coin ends
             somewhere else, so having seen nearly the same game is no help.
  graduate   At school, thinking out loud, it got {spoken}%. Now that it leaves the thoughts out: {silent}%. The thoughts did the work.
             Each was one easy step from the last. Now it has to take all six at once, and 300 endings don't teach it how.
  pointer    Its steps are easier still: 3 places times 3 swaps. With those nine it plays games it has never seen (03:08).
  the push   Edits one thought. Each one after it is right, and builds on the wrong one. It never sees the coin, so it can't
             tell. And two cups never end up in one place, so it stays wrong: {pushed}%, worse than luck. In the lecture a person
             edits a wrong thought, and the rest comes right (09:49).""")
    lab.quiz(
        ("Say the arm went back to B for a rest after every thought, and had the next one from there. How many games would it get right?",
         f"{right(pointer[1, games[:, -1]])}%, luck: all it has is the last swap. Thoughts that don't build on each other are like the lecture's empty\n"
         "  tokens, which didn't help its robot either.", "22:07"),
        ("What would save the blurter: 1,000 games, or six layers in place of one, so that a pass has a step for every swap?",
         "The games help: with 1,000 it gets about two thirds of the others. Six layers leave it at luck. They have room for the six\n"
         "  steps, but 300 endings don't tell them what those are. The graduate at school was shown each one.", "33:31"),
        ("You pay the pointer for every game it ends over the coin. In one it goes wrong twice and ends right. What does it learn?",
         "That both mistakes were fine. So look at where it points after each swap too, and pay for those.", "49:31"),
        ("Thinking made the lecture's robot 16 times slower (13:53). Its graduate was fast again, and nearly as good. Why isn't ours?",
         "What to grab can be seen in one look, once school has taught it where to look. The sixth swap can't:\n  it needs the fifth.", "24:44"))


def slide(lab, coin=None, pair=[0]):
    """The page shows the cups at a pair of places trade, and the coin go along. A cup alone stays put."""
    for turn in np.exp(1j * np.linspace(0, np.pi, 30)):  # half a turn round the point between the two
        z = 245 * np.exp(-1j * np.radians(PANS))  # where the cups stand: ahead + left * 1j, in mm
        z[pair] = z[pair].mean() + (z[pair] - z[pair].mean()) * turn
        for p in range(3):
            lab.view.box(f"cup {p}", z[p].real, z[p].imag, 75, 75, 95, (240, 240, 235), .5)
        if coin is not None:
            lab.view.dots("coin", [z[coin].real, z[coin].imag, 4], (220, 170, 40), 24)
        lab.wait(.03)


def train(x, y, W=None):
    """A small network with one layer of 64 neurons learns to say y (n,) when it hears x (n, k): numbers from 0 to 2, and 3 for
    nothing. W: input weights to start from, after school. Returns those it ends with, and what it says as a function of x."""
    hot = lambda x: np.eye(4, 3)[x].reshape(len(x), -1)  # 0 becomes 1 0 0, 1 becomes 0 1 0, 2 is 0 0 1 and 3 is 0 0 0
    X, Y = hot(x), np.eye(3)[y]
    W = np.random.default_rng(0).normal(size=(X.shape[1], 64)) if W is None else W
    split = lambda both: np.split(both.reshape(-1, 64), [len(W)])  # into the weights to its neurons, W, and from them, V

    def loss(both):  # the cross-entropy, with a light pull on the weights towards 0, and its gradient
        W, V = split(both)
        h = np.maximum(X @ W, 0)
        says = log_softmax(h @ V.T, 1)  # log of the chance it gives each answer
        off = (np.exp(says) - Y) / len(Y)
        return 5e-4 * both @ both - np.sum(Y * says) / len(Y), 1e-3 * both + np.r_[X.T @ (off @ V * (h > 0)), off.T @ h].ravel()
    W, V = split(minimize(loss, np.r_[W, np.zeros((3, 64))].ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x)
    return W, lambda x: (np.maximum(hot(x) @ W, 0) @ V.T).argmax(1)


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_follow(place, swaps):
    rows = []
    for s in swaps:
        was = place
        if place in SWAPS[s]:
            place = sum(SWAPS[s]) - place
        rows.append([was, s, place])
    return rows


def worked_thought(net, pan, swap):
    return net(np.argmin(np.abs(PANS - pan)), swap)


if __name__ == "__main__":
    with kit.Lab(__doc__) as lab:
        main(lab)
