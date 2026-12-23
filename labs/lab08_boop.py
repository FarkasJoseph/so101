"""Lab 8. Boop                                                after lecture 8, World Models

Your arm has no sense of touch. Today it learns to dream instead: to say where it will be before it gets there. Two brains
learn that from the same half minute. Then the arm dances, you lean on it, and we see if a dream can feel a finger.

You need    a finger, and the desk clear for 35 cm around the arm. About 15 minutes
You write   dream() and surprise(), 5 lines
The idea    a world model says what happens next, given the state, the action and a memory (19:02). What becomes of it
            when it lives on its own predictions (33:18), and when it may look at the real thing again (64:16)
"""
import numpy as np

import kit
from kit import HZ  # 50 ticks a second

REACH = .27  # m, from the shoulder's turning axis to the tip of the gripper


# ---- your part -------------------------------------------------------------------------------------------------------

def dream(step, seen, goals):
    """Look once, then shut your eyes. seen: the shoulder's last two readings (deg), the newest last. goals: what the motor
    will be told at each tick from now on (n,). step(two, goal) is the brain: from two readings in a row and the goal that
    comes next, it says what the next reading will be. Return the readings it expects, one for each goal (n,)."""
    raise NotImplementedError


def surprise(step, q, goals, k):
    """How far the newest reading is from where a dream of k ticks ends: in deg, never negative. q: all readings so far, the
    newest last. goals: goals[i] was sent one tick before q[i] was read. The dream starts k ticks ago. It knows what had
    been read by then, and every goal up to now."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global dream, surprise
    def toy_brain(two, goal): return two[1] + .5 * (two[1] - two[0]) + .1 * (goal - two[1])
    q, goals = np.array([0, 1, 3, 4, 4, 2, 1, 3, 6.]), np.array([0, 5, 2, 8, 1, 0, 9, 7, 3.])
    dream = lab.yours(dream, worked_dream, (toy_brain, q[:2], goals[2:3]), (toy_brain, q[:2], goals[2:]))
    surprise = lab.yours(surprise, worked_surprise, (toy_brain, q[:6], goals[:6], 1), (toy_brain, q, goals, 4))

    rng = np.random.default_rng(lab.args.seed)
    pose = lab.pose(1000 * REACH, 0, 160, 30)

    def dance(goals, each=lambda seen, sent: None):
        """The shoulder follows these goals (deg), the other joints stay put. Returns the shoulder's readings. At every tick
        each(seen, sent) gets the readings and goals so far, and ends the dance by returning True."""
        path, seen = pose + lab.sag(pose) + goals[:, None] * [1, 0, 0, 0, 0], []
        lab.go(path[0], lift=False)
        lab.play(path, each=lambda k, now: seen.append(now[0]) or each(np.array(seen), goals[:k + 1]))
        return np.array(seen)

    def off(who, k):
        """How far this brain's dreams of k ticks are off at the end (deg), for every tick of the last dance."""
        return np.array([surprise(brains[who], q[:t], goals[:t], k) for t in range(k + 2, len(q) + 1)])

    def alarm(who, seen, sent):
        """Is this brain's dream of 5 ticks ago too far from the newest reading?"""
        return len(seen) > 10 and surprise(brains[who], seen, sent, 5) > limit[who]  # the first dream needs a few readings

    lab.on()
    lab.grip(10)  # as far open as the ghosts are drawn
    lab.say("\nOnly the shoulder will move, left and right. 50 times a second its motor is sent a goal, the angle to go to, and answers\n"
            "with a reading, the angle it is at. Call that a tick. Two brains learn to say what the next reading will be, from the\n"
            "last two. The driver also hears every goal that is sent. The passenger only sees the readings.")
    lab.ready("Hands off. The shoulder fidgets for 30 s, and both brains learn from it.", "Enter to start.")
    goals = fidget(rng, 30)
    q = dance(goals)
    brains = {"driver": learn(q, goals, 1), "passenger": learn(q, goals, 0)}
    lab.say(f"\nOne tick ahead, the driver is off by {off('driver', 1).mean():.2f} deg on average, and the passenger by {off('passenger', 1).mean():.2f}.\n"
            "Next, each looks once, shuts its eyes and dreams 3 s: 150 ticks, each from the ones before it.")
    bets = [lab.bet(f"How far off is the {who}'s dream after those 3 s, on average?", "deg, 0 to 60", g) for who, g in (("driver", 5), ("passenger", 7))]

    for who, color, turn in ("driver", (244, 114, 48), 25), ("passenger", (26, 158, 107), -25):
        lab.view.ghost(who, [turn, *pose[1:]], color)
    lab.ready("Open the page. Two ghosts have joined the arm: the driver's dream in orange, the passenger's in green. Hands off, and\n"
              "   watch them. The arm dances something new for 30 s, and every 3 s both open their eyes for a moment.", "Enter to start.")
    goals, dreams = fidget(rng, 30), {who: np.zeros(0) for who in brains}

    def ghosts(seen, sent):
        n = len(seen)
        for who in brains:
            if n % 150 == 2:  # every 3 s: two looks, and the dream of the next 3 s
                dreams[who] = np.r_[dreams[who], dream(brains[who], seen[-2:], goals[n:n + 150])]
            if n > 2 and n % 2:
                lab.view.ghost(who, [dreams[who][n - 3], *pose[1:]])

    q = dance(goals, ghosts)
    lab.view.plot("dreams of 3 s (the driver's hides the arm)", np.arange(2, len(q)) / HZ, {"the arm": q[2:], **dreams}, "s", "deg")
    miss = {who: {k: off(who, k).mean() for k in (1, 5, 25, 150)} for who in brains}
    lab.reveal([(who, *np.round(list(miss[who].values()), 2), bet) for who, bet in zip(brains, bets)],
               ("deg off, by ticks dreamed", "1", "5", "25", "150", "you said"))
    limit = {who: 8 * miss[who][5] for who in brains}  # deg: over this its alarm rings

    lab.say("\nCan a dream feel a finger? From now on both brains look at every tick, dream 5 ticks ahead, and compare that with what comes.\n"
            "Each has an alarm. It rings for as long as that brain is off by more than eight times its usual.")
    bets = [lab.bet(f"You lean on the arm 5 times, 2 s each. For how many of those 10 s does the {who}'s alarm ring?", "s, 0 to 10", 10) for who in brains]

    for who in brains:
        lab.view.ghost(who, None)
    lab.ready("The arm dances for another 30 s. Lean on the side of the gripper with a fingertip, as hard as on a doorbell, for 2 s, and\n"
              "   let go. Do that 5 times. The arm won't stop for you yet, so go along with it. The page's light is red while an alarm rings."
              + "   (simulated finger)" * lab.sim, "Enter to start.")
    if lab.sim:
        lab.bus.hand = finger(rng, lab.bus.t)
    goals = fidget(rng, 30)

    def show_alarms(seen, sent):
        loud = [who for who in brains if alarm(who, seen, sent)]
        lab.view.light("#c43d3d" if loud else "#1a9e6b", " and ".join(loud))

    q = dance(goals, show_alarms)
    felt = {who: off(who, 5) for who in brains}
    rang = {who: np.sum(felt[who] > limit[who]) / HZ for who in brains}  # s
    lab.reveal([(who, miss[who][5].round(2), felt[who].mean().round(2), rang[who].round(1), bet) for who, bet in zip(brains, bets)],
               ("5 ticks ahead", "deg off, nobody there", "deg off, with you", "s of alarm", "you said"))
    lab.view.plot("you leaning on it", np.arange(6, len(q)) / HZ,
                  {"the alarm": np.ones(len(q) - 6), **{who: felt[who] / limit[who] for who in brains}}, "s", "surprise")

    grams = 1000 * limit["driver"] * kit.SERVO_NM / REACH / 9.81  # on the tip, they bend the motor's spring that far
    lab.ready("Now the driver gets the brake: when its alarm rings, the arm stops. Boop it for 30 s, as lightly as you can: on paper\n"
              f"   {round(grams, -1):.0f} g is enough. If it stops by itself, a reading probably came late, as on a busy laptop. "
              "That wasn't in the dream either.", "Enter to start.")
    goals, at = fidget(rng, 30), 0
    while at < len(goals):
        lab.view.light("#1a9e6b")
        at += len(dance(goals[at:], lambda seen, sent: alarm("driver", seen, sent)))
        if at < len(goals):
            lab.bus.sync_write("Goal_Position", {"shoulder_pan": lab.q()[0]})  # stay right here. lab.hold() would let it sag 5 mm
            lab.view.light("#c43d3d", "BOOP")
            lab.say("   Boop!")
            lab.wait(1)

    lab.say("""
What happened
  3 s      One tick ahead the arm goes on much as it was going, goal or no goal. In 3 s it goes where it is told, and nobody
           told the passenger. The lecture's dreams drift even when they know the actions, as mistakes pile up (24:09). The
           driver's mistakes fade: the motor is a spring that pulls the arm to its goal from wherever it is, and the dream too.
  leaning  Nobody tells the passenger the moves, so to it your push is one more of them. A sudden one may wake it for a moment,
           but at its next look it starts from the pushed arm and finds nothing odd. The driver expects the motor to pull the
           arm back to its goal. You don't let it, so it goes on being surprised until you let go.""")
    lab.quiz(
        ("The arm should plan: dream ten ways to move, then do the one that ends best. Which of your two brains can do that?",
         "The driver, which makes it a world model. The passenger dreams the same thing whatever you plan, as a text-to-video model does.", "15:57, 20:02"),
        ("This motor is told where to go. If it were told how fast to go, what would become of the driver's 3 s dreams?",
         "They would drift too. A mistake in speed leaves the dream in the wrong place, and nothing pulls it back.", "24:09"),
        ("DreamZero swaps each frame it dreamed for the camera's, once the arm has moved. What does that buy, and where did you see it?",
         "Mistakes can't pile up. With a look at every tick the passenger did fine, and with one every 3 s it got lost.", "64:16"),
        ("You have a world model in your head too, says the lecture. How does that explain why you can't tickle yourself?",
         "It knows what you told your hand, so it dreams the touch before it comes, like the driver. For someone else's hand it can't.", "13:23"))


def fidget(rng, seconds):
    """Goals for the shoulder (deg), one a tick: twelve slow swings added up, never the same twice."""
    t = np.arange(seconds * HZ) / HZ
    x = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in rng.uniform([.3, .08, 0], [1, .5, 6.3], (12, 3)))
    return x * min(30 / np.abs(x).max(), 40 / HZ / np.abs(np.diff(x)).max())  # 30 deg either way and 40 deg/s at most


def learn(q, goals, hears):
    """A whole brain, 5 weights, found by least squares. hears is 0 for the passenger, who doesn't get the goals."""
    def see(two, goal):
        pull = hears * (goal - two[1])  # the motor is a spring, stretched this far
        return [*two, pull, max(-1, min(1, pull)), 1]  # its first degree has a weight of its own: the sticky gears swallow it
    W = np.linalg.lstsq([see(q[i - 2:i], goals[i]) for i in range(2, len(q))], q[2:], rcond=None)[0]
    return lambda two, goal: np.dot(see(two, goal), W)


def finger(rng, now):
    """The simulated you: a shaky 2 to 4 N every 6 s, one way or the other. First 5 times for 2 s, then 10 pokes."""
    at, lasts = now + 3 + 6 * np.arange(15), np.array([2] * 5 + [.6] * 10)
    newtons = rng.choice([-1, 1], 15) * rng.uniform(2, 4, 15)
    pressed = lambda t: np.clip(np.minimum(t - at, at + lasts - t) / .1, 0, 1)  # each takes 0.1 s to land, and to leave
    return lambda t, q: [REACH * newtons @ pressed(t) * (1 + .3 * np.sin(8 * t)), 0, 0, 0, 0]  # N.m


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_dream(step, seen, goals):
    q = list(seen)
    for goal in goals:
        q.append(step(q[-2:], goal))
    return np.array(q[2:])


def worked_surprise(step, q, goals, k):
    return abs(dream(step, q[-k - 2:-k], goals[-k:])[-1] - q[-1])


if __name__ == "__main__":
    with kit.Lab(__doc__) as lab:
        main(lab)
