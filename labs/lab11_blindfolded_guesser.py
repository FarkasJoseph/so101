"""Lab 11. The blindfolded guesser                  after lecture 11, Frontiers and Open Problems

Your arm can't see, so it bites. You feed it a pen and a box until it knows both by how far they hold its jaws open. Then you
feed it things it has never met. It says what they are and how sure it is, and you bet on how sure. After that your own code
takes over, and it may say that it doesn't know.

You need    a felt-tip pen, a marker 5 mm fatter or more, a box 3 to 4 cm thick, an empty mug up to 9 cm wide, paper, tape.
            About 20 minutes
You write   strangeness(), limit() and answer(), 5 lines
The idea    when a robot should act, think longer or ask (24:36), and how it could know that it doesn't know (26:10)
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

import kit


# ---- your part -------------------------------------------------------------------------------------------------------
# A bite is one number: how far open the jaws were when they met something, in %.

def strangeness(x, memory):
    """How new does a bite feel? x is the bite, memory (n,) has all the bites before it. Return how far x is from the one that
    is most like it."""
    raise NotImplementedError


def limit(memory):
    """How strange may a bite feel before the arm should say it doesn't know? It hasn't met any strangers yet. All it can go by
    is how strange the things it does know feel. So return how strange the strangest bite in memory is to all the others."""
    raise NotImplementedError


def answer(x, memory, kinds, most):
    """What was that? kinds (n,) says what each bite in memory was, as a number: 0 for the pen, 1 for the box, and so on. most is
    the limit. Return the kind of the bite that is most like x, or -1 for "I don't know" if x is too strange."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

OPEN = 60  # %: how far the jaws open before a bite
# what the simulated you feeds it: how many mm it holds the jaws apart, and how much that differs from one bite to the next
MM = {"a pen": (10, .4), "a box": (35, .6), "a marker": (18, .4), "nothing": (0, 0), "a mug": (80, 2), "a fake pen": (10.3, .4)}


def main(lab):
    global strangeness, limit, answer
    a, b = np.array([4., 9, 1, 2.5]), np.array([1, 0, 2, 0])
    strangeness = lab.yours(strangeness, worked_strangeness, (6., a), (0., a), (20., a))
    limit = lab.yours(limit, worked_limit, (np.array([1., 11, 2, 9]),), (np.array([5., 9, 5, 10, 9]),))
    answer = lab.yours(answer, worked_answer, *((x, a, b, 2.) for x in (4.5, .2, 3., 6.4, 40.)))

    lab.ready("Stick a strip of tape across the inside of the jaw that doesn't move, 1 cm from its end. That will be the lower jaw. What\n"
              "   you feed the arm lies across it, between the tape and the end: further in, the jaws are hollow. Hold things by their\n"
              "   far end and keep your fingers out of the mouth. It closes slowly, but with about 1.5 kg. That pushes a mug outwards,\n"
              "   so hold yours tight, its handle pointing away from the arm.")
    lab.say("""
A small network learns from six bites of the pen and six of the box. After that, everything it bites is one or the other. It
picks the likelier and says how sure it is, so that is always 50 to 100%. Of a pen it is about 99% sure. Then come three
things it has never met:

  a marker   thicker than the pen, thinner than the box
  nothing    its mouth stays empty
  a mug      about twice as thick as the box""")
    bets = {thing: lab.bet(f"You feed it {thing}. How sure is it of its answer?", "%, 50 to 100", 50)
            for thing in ("a marker", "nothing", "a mug")}

    rng, words = np.random.default_rng(lab.args.seed), ["a pen", "a box"]  # words: the kinds it knows
    mouth = lab.pose(230, 0, 170, 0)

    def jaws(goal):
        """Sends the jaws towards goal, % open, for a fiftieth of a second. Returns how far open they are then."""
        lab.bus.sync_write("Goal_Position", {"gripper": goal})
        lab.wait(1 / kit.HZ)
        lab.q()  # moves the arm on the page
        return lab.bus.sync_read("Present_Position", ["gripper"], num_retry=3)["gripper"]

    def bite(thing):
        """Closes the jaws slowly until they meet something, and opens them at once. Returns how far open they were, in %."""
        lab.view.light("#999999", thing)
        if lab.sim:
            lab.bus.held = rng.normal(*MM[thing]), 60
            lay(lab, mouth, MM[thing][0])
        behind = []
        for goal in np.arange(OPEN, 0, -.3):  # at most 15% a second
            now = jaws(goal)
            behind.append(now - goal)  # in free air the jaw trails its goal a little
            if len(behind) > 15 and behind[-1] > np.median(behind[5:15]) + 1:  # and 1% more when it has met something
                break
        for goal in np.linspace(now, OPEN, kit.HZ):
            jaws(goal)
        lay(lab, mouth, 0)
        lab.wait(1.5)  # time to take it out
        return now

    def gesture(turn, nod=0, tilt=0):
        """Turns this many degrees, nods twice or puts its head on one side and then the other, and turns back."""
        look, s = mouth + [turn, 0, 0, 0, 0], np.linspace(0, np.pi, 120)[:, None]
        lab.go(look, .1 + abs(turn) / 40)
        lab.play(look + lab.sag(look) + np.sin(2 * s) ** 2 * [0, 0, 0, nod, 0] + np.sin(2 * s) * np.sin(s) * [0, 0, 0, 0, tilt])
        lab.go(mouth, .1 + abs(turn) / 40)

    def learn(thing):
        """Six bites of the same thing."""
        lab.ready(f"Lay {thing} in its mouth. It bites six times, every 7 seconds or so. Each time it opens, take it out and lay it back\n"
                  "   in, the same way round, so that the arm learns how much bites differ.", "Enter, and it bites.")
        bites = [bite(thing) for _ in range(6)]
        lab.say("   It held the jaws " + ", ".join(f"{x:.1f}" for x in bites) + "% open.")
        if np.ptp(bites) < 2.5 and min(bites) > 1.5:  # they agree, and it wasn't biting on air
            return bites
        lab.say("   At least one of those missed it. Once more, all six, and nearer the end of the jaw.")
        return learn(thing)

    lab.on()
    lab.grip(OPEN, 3)
    lab.go(mouth)
    memory, kinds = np.array(learn("a pen") + learn("a box")), np.repeat([0, 1], 6)
    net = train(memory, kinds)

    lab.say("\nIt has learned. From now on it moves after every bite, so take things out as soon as the jaws open. It turns to its left\n"
            "for a pen, to its right for a box, and nods: the surer, the deeper.")
    rows = []
    for thing in ("a pen", *bets):
        lab.ready(f"Feed it {thing}.", "Enter, and it bites.")
        x = bite(thing)
        k, sure = net(x)[0].argmax(), net(x).max()
        lab.view.light(("#257de0", "#f47230")[k], f"{words[k]} {sure:.1%}")
        gesture((-45, 45)[k], nod=50 * sure - 25)
        lab.say(f'   {x:.1f}% open. It says "{words[k]}", and is {sure:.1%} sure.')
        rows.append((thing, f"{x:.1f}", words[k], f"{100 * sure:.1f}", bets.get(thing, "")))
    lab.reveal(rows, ("you fed it", "jaws, % open", "it said", "how sure, %", "you said"))
    at = np.linspace(0, OPEN, 241)
    lab.view.plot("how sure the net is", at, {"%": 100 * net(at).max(1)}, "jaws, % open")

    strangest = limit(memory)
    most = np.clip(3 * strangest, .5, 2)  # any less, and a steady hand has it ask for ever. Any more, and an empty mouth may pass for a pen
    lab.say(f"""
The chart on the page shows how sure it is of any bite. It has its doubts in one place only.

Now your code takes over. It isn't trained, it just remembers those twelve bites. The strangest was {strangest:.1f}% from the nearest other
one. Twelve don't show everything, so the arm allows {most:.1f}%. If a bite is stranger, it puts its head on one side and asks you what
it was. Then it remembers that one too, under whatever name you give it.""")
    lab.ready("Make one more thing it has never met, a fake pen: roll a strip of paper up tight until it is as thick as the pen, and tape it.")
    bet = lab.bet("You feed it those three again, and then the fake pen. How many of the four will it ask about?", "0 to 4", 4)

    def meet(thing):
        """You feed it a thing until your code knows it, four times at most. Returns how often it asked, and what it said in the end."""
        nonlocal memory, kinds
        for asked in range(4):
            lab.view.plot("how strange it is to your code", at,
                          {"strangeness, %": [strangeness(x, memory) for x in at], "the limit": np.full(len(at), most)}, "jaws, % open")
            lab.ready(f"Feed it {thing}{' again' if asked else ''}.", "Enter, and it bites.")
            x = bite(thing)
            k = int(answer(x, memory, kinds, most))
            if k >= 0:
                lab.view.light("#1a9e6b", words[k])
                gesture((-45, 45, 0)[min(k, 2)], nod=25)
                lab.say(f'   {x:.1f}% open. It says "{words[k]}".')
                return asked, words[k]
            lab.view.light("#999999", "?")
            gesture(0, tilt=30)
            name = lab.ask(f"{x:.1f}% open. It doesn't know that one. What is it?", thing) or thing
            if name not in words:
                words.append(name)
            memory, kinds = np.r_[memory, x], np.r_[kinds, words.index(name)]
        lab.say("   Four bites, and it still doesn't know. On to the next.")
        return 4, "?"

    met = {thing: meet(thing) for thing in ("nothing", "a marker", "a mug", "a fake pen")}
    lab.reveal([(thing, *met[thing]) for thing in met], ("you fed it", "times it asked", "then it said"))
    lab.reveal([("how many it asked about", bet, sum(asked > 0 for asked, _ in met.values()))])
    lab.say(f"""
What happened
  the net     It learned where pens end and boxes begin, and nothing else. The further from that line, the surer it gets, however
              new the thing is. So an empty mouth is the best pen it ever bit, and your mug the best box.
  your code   Asks when even the nearest bite it remembers is more than {most:.1f}% away, on whichever side. See the second chart.
  the fake    To a blindfolded arm, whatever is as thick as the pen is the pen: something new can look familiar (27:43). If the
              arm did ask about yours, it was a little thicker or thinner. To catch a perfect fake, the arm would have to allow
              so little that it asked about the real pen too. It takes another sense to tell them apart.
  the names   Each is a word from you and one more bite in memory. No weight was trained (36:25). A mug's bites differ more than
              a pen's, so it can take a few.""")
    lab.quiz(
        (f"The net was {rows[1][3]}% sure of the marker. Would it help to bite it a hundred times and take the average?",
         "No. It would be about as sure as before, and neither of its two answers is right. More bites, or more thinking, help\n"
         "  when the right one is among them. When it isn't, ask.", "26:10"),
        ("You train five nets on the same twelve bites, and the arm asks you when they disagree. Does that catch the mug?",
         "No. In a test with 270 nets, small and large, every one said that it's a box. They learned from the same bites, so they\n"
         "  are wrong together.", "26:42"),
        ("Back to the net. You add a third answer, mug, and train it some more, on bites of the mug only. What does it call the box?",
         "A mug, most likely. Nothing in that training says that a box is still a box. Your code doesn't forget like that, but its\n"
         "  memory only grows, so one day it has to choose what to throw away (40:29).", "34:51"))


def lay(lab, mouth, wide):
    """The page shows something round and `wide` mm thick across the lower jaw, or nothing if that is 0."""
    turn, side = np.linspace(0, 2 * np.pi, 40), [0, 40 * (wide > 0), 0]
    ring = lab.tip(mouth) + [-6, 0, 3 + wide / 2] + wide / 2 * np.c_[np.cos(turn), 0 * turn, np.sin(turn)]
    lab.view.line("in its mouth", np.r_[ring - side, ring + side], (120, 120, 130), 3)


def train(bites, kinds):
    """The network, as small as they come: a score for the pen and one for the box, each a weight times the bite plus an offset,
    and a softmax that turns the two into chances. Returns the function from bites (n,) to chances (n, 2)."""
    def chances(w, x):
        return softmax(np.outer((x - bites.mean()) / bites.std(), w[:2]) + w[2:], axis=1)
    # the cross-entropy, and a light pull on the weights towards 0
    w = minimize(lambda w: .003 * w @ w - np.log(chances(w, bites)[range(len(kinds)), kinds]).mean(), np.zeros(4)).x
    return lambda x: chances(w, x)


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_strangeness(x, memory):
    return np.abs(memory - x).min()


def worked_limit(memory):
    return max(strangeness(x, np.delete(memory, i)) for i, x in enumerate(memory))


def worked_answer(x, memory, kinds, most):
    if strangeness(x, memory) > most:
        return -1
    return kinds[np.abs(memory - x).argmin()]


if __name__ == "__main__":
    with kit.Lab(__doc__) as lab:
        main(lab)
