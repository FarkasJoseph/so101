"""Lab 3. Green light, red light                       after lecture 3, Imitation Learning

A playground game: stir the air while the light says GO, freeze while it says STOP. You play it first, leading the arm by
hand, and two copies of you learn from that. The goldfish sees only the light. The elephant sees the light and remembers
its last move. Then each of them plays alone.

You need    nothing but the arm and this screen. About 20 minutes
You write   elephant() and alone(), 7 lines
The idea    behaviour cloning is a fit to (state, action) pairs (03:40), and what the state should hold (28:50)
"""
import numpy as np

import kit
from kit import HZ  # 50 ticks a second


# ---- your part -------------------------------------------------------------------------------------------------------

def elephant(light, move):
    """Behaviour cloning by counting. light and move are your game, a 0 or a 1 for each tick (n,): light is 1 at GO, move is
    1 while you stir. At each tick the elephant sees the light now and your move one tick before. That makes four cases, so
    it needs no network, only a table. Return P (2, 2): of the ticks with light l and a move m just before them, P[l, m] is
    the share on which you stirred. Leave out the first tick: nothing came before it."""
    raise NotImplementedError


def alone(P, light, dice, last=0):
    """A copy plays by itself. At each tick it looks up P[the light, its own last move], and stirs if that is more than this
    tick's number in dice (n,). So with dice of 0.5 it makes the likelier move. last is its move before the first tick.
    Return its moves (n,), 1 for a stir. (Look things up with ints: P[1, True] means something else to numpy.)"""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global elephant, alone
    elephant = lab.yours(elephant, worked_elephant, np.array([[0, 0, 0, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 1, 1, 1]]))
    P, light = np.array([[.2, .6], [.7, .4]]), np.array([0, 0, 1, 1, 1])
    alone = lab.yours(alone, worked_alone, (P, light, np.full(5, .5)), (P, light, np.array([.5, .65, .5, .65, .5]), 1))

    rng = np.random.default_rng(lab.args.seed)
    circle = np.array([lab.pose(220 - 25 * np.cos(a), 25 * np.sin(a), 120, 60) for a in np.arange(60) * np.pi / 30])  # 1.2 s a turn
    lab.view.line("circle", [lab.tip(q) for q in circle])
    circle += [lab.sag(q) for q in circle]  # goals a little high, for the arm's weight
    lab.on()
    lab.go(circle[0], lift=False)

    light, tick = lights(rng, 60), iter(range(60 * HZ))
    # for --sim: somebody 0.3 to 0.5 s late, and done half a second early, as record() wants it
    person = circle[np.cumsum(np.roll(light, rng.integers(15, 26))) % 60][:-HZ // 2]
    _, path = lab.record("The light shows here and on the page. At GO, stir the air with the gripper: circles about 5 cm across, like\n"
                         "   the blue one on the page, one a second. At STOP, freeze. The first 10 s are practice.",
                         60, person, each=lambda t, q: show(lab, light, next(tick)))
    light, move = light[10 * HZ:], stirring(lab, path)[10 * HZ:]
    n = 30 * HZ  # the copies learn from this much, and are tested on the other 20 s
    plot = lambda who, light, move: lab.view.plot(who, np.arange(len(light)) / HZ, {"light": .1 + .9 * light, "move": .9 * move}, "s")
    plot("you", light[n:], move[n:])
    right, late = round(100 * np.mean(light == move)), reaction(light[:n], move[:n])
    lab.say(f"   You did what the light said {right}% of the time. Most of the rest is reaction time: {late} s from GO to stir.")
    g, E = [move[:n][light[:n] == l].mean() for l in (0, 1)], elephant(light[:n], move[:n])
    copies = {"goldfish": np.c_[g, g], "elephant": E}  # the goldfish's table is the same whatever its last move was
    test = [100 * ((P[light[1:], move[:-1]] > .5) == move[1:])[n:].mean() for P in copies.values()]
    lab.say(f"\nBoth copies learned from 30 s of that. The test is the 20 s after it, which they haven't seen. There the goldfish makes\n"
            f"the same move as you {test[0]:.0f}% of the time, and the elephant {test[1]:.0f}%.")
    bets = [lab.bet(f"The {who} plays alone for 15 s. How much of the time will it do what the light says?", "%", guess)
            for who, guess in zip(copies, (85, 99))]

    def play(who, seconds, roll=False, last=0):
        """A copy plays alone: the light and its moves, tick by tick. It sees nothing of the arm, so alone() can go first."""
        lab.say(f"\nThe {who} plays. Hands off.")
        light = lights(rng, seconds)
        move = alone(copies[who], light, rng.random(len(light)) if roll else np.full(len(light), .5), last).astype(int)

        def each(k, q):
            show(lab, light, k)
            if k % 10 == 9:
                plot("a copy, alone", light[:k + 1], move[:k + 1])
        lab.go(circle[0], lift=False)
        lab.play(circle[np.cumsum(move) % 60], each=each)  # a stir takes it one step on round
        return light, move

    got = [round(100 * np.mean(np.equal(*play(who, 15)))) for who in copies]
    lab.reveal([("you, % right", "", right)] + [(f"{who} alone, % right", b, r) for who, b, r in zip(copies, bets, got)])

    lab.say("\nNothing is broken: it was right at every STOP. All the elephant knows is how often you stirred:")
    lab.reveal([(l, *p) for l, p in zip(("light at STOP", "light at GO"), np.round(E, 2))], ("", "after a still tick", "after a stir"))
    lab.say("\nNext, the light waits at STOP until you shove the gripper. The elephant can't tell a shove from a move of its own, so\n"
            "its last move will read stir, once. Then the game goes on.")
    bet = lab.bet("How much of the 15 s after your shove will it spend stirring?", "%", 50)
    lab.say("\n>> Push the gripper sideways with one finger until it gives a little, then take your hand away." + "   (simulated hand)" * lab.sim)
    show(lab, [0, 0], 0)
    rest = lab.q()
    if lab.sim:  # a finger: 8 N at the tip for half a second
        lab.bus.hand = lambda t, q, t0=lab.bus.t: np.array([1.5 * (t < t0 + .5), 0, 0, 0, 0])
    while np.abs(lab.q() - rest).max() < 1:  # until a joint gives 1 degree, at about 5 N
        lab.wait(1 / HZ)
    lab.wait(.5)  # time for your finger to get away: the circle may start towards it
    _, shoved = play("elephant", 15, last=1)
    lab.reveal([("elephant shoved, % stirring", bet, round(100 * shoved.mean()))])

    lab.say(f"\nSo far it made the likelier move every time. Now it rolls dice, 50 times a second: where the table says {E[1, 0]:.2f}, it\n"
            f"stirs on {100 * E[1, 0]:.0f} rolls in 100. Before, it stirred on none.")
    bet = lab.bet("How long after a GO will it start, on average?", "s", .1)
    play("elephant", 20, roll=True)
    hour = lights(rng, 3600)
    rolled = reaction(hour, alone(E, hour, rng.random(len(hour))))
    lab.reveal([("with dice, s from GO to stir (an hour in software)", bet, rolled), ("you, s from GO to stir", "", late)])
    lab.say(f"""
What happened
  The test   It fed the elephant YOUR last move, and you mostly go on doing what you were doing. So every cell of its table
             says "same again", whatever the light. That scores {test[1]:.0f}% and misses only your starts and stops. The lecture calls
             this causal confusion (29:53): your last move predicts the next one, but the light is the reason for it.
  Alone      Now the last move was its own, and it started out still. Same again, all through GO. The shove only got it stuck
             the other way. Cloned drivers have got stuck like this at red lights, in a simulator (Codevilla et al., 2019).
  Goldfish   With only the light to go on, it learned the light. It even beats you: you stirred on most ticks of a GO, so it
             stirs on all of them, the first one too.
  The dice   The table was right. Taking the likelier move every time rounds its {100 * E[1, 0]:.1f}% down to never, and that froze it.
             With dice, a stir comes up after about {1 / E[1, 0]:.0f} ticks: it copied your {late} s too. But only on average, some at once
             and some after a second, since nothing it sees says how long ago the light changed.""")
    lab.quiz(
        (f"The test said {test[1]:.0f}%. With the same recording, what should it have asked?",
         "How it plays those lights with its OWN last moves. That is your alone(), and it would have sat still.", "07:46"),
        ("In the lecture's drawer story, which signal is the last move, and which is the light?",
         "The gripper's 10 N spike is the last move: it comes before every pull. Seeing the handle in the gripper is the light.", "30:24"),
        ("One round of DAgger: label each tick of the elephant's frozen game with what the light said, add them to yours, count again. What now?",
         "It starts at the first GO, then never stops: a frozen game has no stirs in it, so nothing on when to end one. More rounds fix that.", "18:30"),
        ("Remembering its last move made the elephant worse. It decides 50 times a second: would once a second help?",
         "Yes: it plays, up to a second late. You react within a second, so each GO shows it one still tick at most, then a stir. Stir wins.", "29:21"))


def lights(rng, seconds):
    """The light at each tick. It starts at STOP and changes after 1.5 to 4 s, so nobody can see it coming."""
    return np.repeat([0, 1] * seconds, rng.integers(75, 200, 2 * seconds))[:seconds * HZ]


def show(lab, light, k):
    """The light at tick k, on the page and here. It goes out at the end."""
    end = k == len(light) - 1
    if end or k == 0 or light[k] != light[k - 1]:
        color, code, word = ("#aaaaaa", 0, "") if end else ("#1a9e6b", 42, "GO") if light[k] else ("#c43d3d", 41, "STOP")
        lab.view.light(color, word)
        print(f"\r\033[97;{code}m{word:^40}\033[0m", end="\r", flush=True)


def stirring(lab, path):
    """Your move at each reading: a stir while the tip goes faster than its average over the game, and through any stop
    shorter than 0.5 s."""
    tips = np.array([lab.tip(q) for q in path])
    speed = np.linalg.norm(tips[10:] - tips[:-10], axis=1)  # mm in 0.2 s
    grow = lambda x: np.convolve(x, np.ones(HZ // 2), "same") > 0  # makes every run of ones 0.25 s longer at each end
    return np.pad(~grow(~grow(speed > speed.mean())), 5, "edge").astype(int)  # stirs grow over the short stops, then shrink back


def reaction(light, move):
    """From GO to stir, s on average: the GO ticks spent still, shared out over the stirs begun."""
    return round(np.sum((light == 1) & (move == 0)) / np.sum((light[1:] == 1) & (move[1:] > move[:-1])) / HZ, 2)


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_elephant(light, move):
    last, light, move = move[:-1], light[1:], move[1:]
    return np.array([[move[(light == l) & (last == m)].mean() for m in (0, 1)] for l in (0, 1)])


def worked_alone(P, light, dice, last=0):
    moves = []
    for l, d in zip(light, dice):
        last = int(P[l, last] > d)
        moves.append(last)
    return np.array(moves)


if __name__ == "__main__":
    with kit.Lab(__doc__) as lab:
        main(lab)
