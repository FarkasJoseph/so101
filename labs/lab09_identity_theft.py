"""Lab 9. Identity theft                                after lecture 9, Generalist Robot Policies

A turtle and a giraffe share this arm. The turtle keeps its neck pulled in, the giraffe stretches it up, and all that either
has ever learned is to say no, each in its own way. One network learns to be both. Then you take the turtle by the head,
stretch its neck, and ask it something.

You need    nothing but the arm and 40 cm of clear space around it. About 20 minutes
You write   pad(), one_expert() and two_heads(), 5 lines
The idea    one model for many robots, with a head for each or one for all (45:42), and how it knows which it is (48:14)
"""
import numpy as np

import kit

TURTLE, GIRAFFE = np.array([0, -90, 75, 50, 0.]), np.array([0, -30, 0, 50, 0.])  # deg: how each of them sits
SPREAD = [30, 8, 8, 20, 30]  # deg: how much that differs from one example to the next
BASE, WRIST = 0, 4  # the turtle's motor and the giraffe's
N, COPIES = 200, 200  # ticks in a no, 50 a second, and examples from each robot


# ---- your part -------------------------------------------------------------------------------------------------------
# The lecture's two designs share a backbone, here 300 neurons that look at the five joint readings. You write what comes next.

def pad(wave, motor):
    """The action space both robots share (47:13). wave (n,) is a robot's own action: how far its only motor turns from where
    it was, in degrees, at each tick. motor says which of the arm's five that is, 0 to 4. The network always answers for all
    five. Return the robot's action in that shape, (n, 5)."""
    raise NotImplementedError


def one_expert(H, A, robot):
    """One output layer for everybody, like pi0's action expert (47:13). H (n, h) is what the backbone's h neurons made of n
    examples. A (n, m) holds the padded action of each, as one long row. robot (n,) says whose it is: 0 for the turtle, 1 for
    the giraffe. fit(H, A) gives the weights W (h, m) for which H @ W is nearest A, by least squares. Return the weights that
    this design learns."""
    raise NotImplementedError


def two_heads(H, A, robot):
    """An output layer for each robot, like CrossFormer's heads (46:13). The same arguments. Return the weights of both, the
    turtle's first: (2, h, m)."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global pad, one_expert, two_heads
    rng = np.random.default_rng(lab.args.seed)
    H, A, robot = np.full((4, 1), 10.), np.array([[100.], [500], [100], [100]]), np.array([0, 1, 0, 0])
    pad = lab.yours(pad, worked_pad, (np.array([1., 2, 3]), 0), (np.array([1., 2, 3, 4, 5]), 4))
    one_expert = lab.yours(one_expert, worked_one_expert, (H, A, robot))
    two_heads = lab.yours(two_heads, worked_two_heads, (H, A, robot))

    lab.say("""
The turtle has one motor, the base, and says no by swaying. The giraffe has one motor, the wrist, and says no by twisting its
head. Each says no 200 times, always begun a little differently, with the base and wrist turned this way and that, and all 400
go in one pile. Ask a network something, and it reads the five joints once and answers with 4 s of motion for all five.

  numb         your one_expert(), but the joint readings are kept from it, in training too
  one expert   your one_expert(), with the readings
  two heads    your two_heads(), with the readings. You tell it which robot it is

Bet from 0 to 100: 100 is as big as that robot's own no, 0 is none of it.""")
    bets = [lab.bet(question, "0 to 100", guess) for question, guess in (
        ("Numb. It stands like the giraffe, you ask, and it says no. How big is the sway?", 0),
        ("And the twist?", 100),
        ("One expert. It sits like the turtle and says no like the turtle. Then you pull its head up to where the giraffe has\n"
         "     its own, and ask again. How big is the sway now?", 100),
        ("Then you leave its head halfway between those two places. How big is the sway?", 100),
        ("Two heads. It stands like the giraffe, and you tell it that it's the turtle. How big is the sway?", 0))]

    lab.on()
    lab.grip(40)  # an open beak, so you can see it twist
    lab.go(TURTLE)
    lab.say("\nThe turtle came with its data. This is its no.")
    t = np.linspace(0, np.pi, N)
    sway = pad(22 * np.sin(4 * t) * np.sin(t), BASE)  # gently in and out, at up to 70 deg/s
    lab.play(TURTLE + lab.sag(TURTLE) + sway)
    lab.go(GIRAFFE)
    nos = np.array([sway, pad(your_twist(lab), WRIST)])

    robot = np.repeat([0, 1], COPIES)
    q = np.array([TURTLE, GIRAFFE])[robot] + rng.normal(size=(2 * COPIES, 5)) * SPREAD
    A = nos.reshape(2, -1)[robot]
    H = backbone(q)
    numb, expert, heads = one_expert(backbone(0 * q), A, robot), one_expert(H, A, robot), two_heads(H, A, robot)
    lab.say("\nYour twist went into the pile 200 times, and all three have learned.")

    def sizes(did):
        """How big each robot's no is in a movement (N, 5), in %: the multiple of it that fits best. The page shows it too."""
        a, b = [max(0, round(100 * np.sum(did * no) / np.sum(no * no))) for no in nos]
        lab.view.light(f"color-mix(in srgb, #257de0 {a / max(1, a + b):.0%}, #f47230)", f"turtle {a}%<br>giraffe {b}%")
        return a, b

    def ask(text, W, feels=1):
        """The network with output weights W answers, and the arm does it. feels=0 makes it numb. Returns the two sizes."""
        lab.view.light("#999999", "?")
        lab.ready(text, "Enter, and it answers.")
        q = lab.q()
        did = lab.play(q + lab.sag(q) + answer(W, feels * q)) - q
        lab.view.plot("its last answer", np.arange(N) / kit.HZ, {"base": did[:, BASE], "wrist": did[:, WRIST]}, "s", "deg")
        a, b = sizes(did)
        lab.say(f"   A sway of {a}% and a twist of {b}%.")
        return a, b

    lost = ask("Numb, standing like the giraffe. Hands off, and ask it if it knows who it is.", numb, feels=0)
    lab.go(TURTLE)
    ask("One expert, sitting like the turtle. Hands off, and ask it if it is a giraffe.", expert)
    lab.view.ghost("giraffe", GIRAFFE, (244, 114, 48))
    lab.record("Pull its head, the gripper, up to where the giraffe had its own: the orange arm on the page.",
               10, [lab.q(), GIRAFFE + rng.normal(0, 6, 5)])
    stolen = ask("Hands off, and ask it again: is it a giraffe?", expert)
    lab.view.ghost("turtle", TURTLE, (37, 125, 224))
    tour = [lab.q(), GIRAFFE + [50, 0, 0, 0, 0], GIRAFFE - [0, 0, 0, 0, 60], TURTLE, (TURTLE + GIRAFFE) / 2 + rng.normal(0, 6, 5)]
    lab.record("Now the page says who it would be if you asked. Swing it a bit to one side, twist its head, move its neck: what does it\n"
               "   go by? Then leave its head halfway between the blue arm and the orange one.",
               25, tour, each=lambda t, q: sizes(answer(expert, q)))
    torn = ask("Hands off, and ask it if it is sure.", expert)
    lab.go(GIRAFFE)
    told = ask("Two heads, standing like the giraffe. You tell it that it's the turtle. Hands off, and ask it if that's true.", heads[0])
    lab.go(TURTLE)

    lab.reveal([("numb, sway %", bets[0], lost[0]), ("numb, twist %", bets[1], lost[1]),
                ("one expert, pulled up, sway %", bets[2], stolen[0]), ("one expert, halfway, sway %", bets[3], torn[0]),
                ("two heads, told it's the turtle, sway %", bets[4], told[0])])
    lab.say(f"""
What happened
  numb        Nothing it gets says which robot it is. The squared error is then least at the average of the pile: half a sway and
              half a twist, at once. pad()'s zeros are no clue. They are in what it has to answer, not in what it sees.
  one expert  Nobody told it that it was the turtle. It went by its joints (50:20), and of those by the neck you stretched: the
              base and wrist were turned this way and that in both robots' data. So it denied being a giraffe, {stolen[1]}% in giraffe.
  halfway     No example begins there, so nothing shows it where to switch, and it slides from one answer to the other: {torn[0]}% and
              {torn[1]}% where you left it.
  two heads   It denied being the turtle, in turtle. You name the head, and its joints have no say in it (49:49). The size, {told[0]}%,
              is a guess: the turtle's head had never been up there.
  One can be fooled, and the other has to be told.""")

    bet = lab.bet("One more. One expert, with the readings, but it learned with a loss that skips pad()'s zeros: each robot is\n"
                  "     graded on its own motor only. LeRobot's pi0 skips them too. It sits like the turtle. How big is the twist?", "0 to 100", 0)
    skips = heads.sum(0)  # what that comes to: each head learned its own motor and zeros for the rest, so add them up
    last = ask("Zeros skipped, sitting like the turtle. Hands off, and ask it if it is a giraffe.", skips)
    lab.reveal([("zeros skipped, twist %", bet, last[1])])
    lab.say("""
  The zeros were no clue, but they were a lesson: that motor isn't yours, keep it still. Skip them, and nothing tells the turtle
  what its wrist should do, so it does what the giraffe's does. A real turtle has no wrist to send that to, so LeRobot gets away
  with it. Here the two share a body.""")
    lab.quiz(
        ("The turtle's elbow servo dies, and the new one reads 60 degrees too low. What does each design do now?",
         "The single expert starts turning into the giraffe, as its neck reads half stretched. Two heads stay whoever you say.", "56:00"),
        ("Train the numb one with lab 6's flow matching in place of squared error. What do you see when you ask it?",
         "One whole no, the turtle's or the giraffe's, by the luck of the noise. It stops mixing, but still can't tell who it is.", "17:28"),
        ("A dog with 12 motors joins the data. What has to change in each design?",
         "Both have to read 12 joints. Heads: one more head, and the others stay. The single expert: 12 columns in place of 5, so more\n"
         "  zeros for the others. LeRobot's pi0 has room for 32.", "46:43"),
        ("How would you make the single expert theft-proof, without a second head?",
         "Tell it who it is, as one more input. pi0 has to work it out, but that's a choice, not a rule. And show it some turtles with\n"
         "  their necks out, or it may still go by the neck.", "50:20"))


def your_twist(lab):
    """The no you teach the giraffe: how far its wrist turns at each tick (N,), in deg."""
    hand = GIRAFFE + np.outer(32 * np.sin(np.linspace(0, 4 * np.pi, 100)), [0, 0, 0, 0, 1])
    _, path = lab.record("The giraffe's no is yours to make up. Twist its head, the gripper, slowly left and right, 30 degrees or more.",
                         5, hand)
    turn = np.convolve(path[:, WRIST], np.ones(7) / 7, "valid")  # smoother
    slow = max(1, np.abs(np.diff(turn)).max() * kit.HZ / 70)  # to 70 deg/s: an answer can be bigger, and the arm's limit is 90
    no = np.interp(np.arange(N) / slow, np.arange(len(turn)), turn - turn[0])
    if np.ptp(no) < 20:
        lab.say(f"   That was {np.ptp(no):.0f} degrees in all, too small to see. Once more, and start right away.")
        return your_twist(lab)
    return no


def backbone(q):
    """What both designs share: joint readings (n, 5) in, 300 numbers each out. Its neurons have random weights, as in lab 6."""
    rng = np.random.default_rng(0)
    return np.maximum((q - (TURTLE + GIRAFFE) / 2) / 45 @ rng.normal(size=(5, 300)) + rng.normal(size=300), 0)


def fit(H, A):
    """The weights W for which H @ W is nearest A, by least squares. The .1 keeps them small, and the answers smooth."""
    return np.linalg.solve(H.T @ H + .1 * np.eye(H.shape[1]), H.T @ A)


def answer(W, q):
    """What the output weights W make of joint readings q (5,): how far each joint turns from there, tick by tick (N, 5)."""
    return (backbone(q[None]) @ W).reshape(N, 5)


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_pad(wave, motor):
    action = np.zeros((len(wave), 5))
    action[:, motor] = wave
    return action


def worked_one_expert(H, A, robot):
    return fit(H, A)


def worked_two_heads(H, A, robot):
    return np.array([fit(H[robot == r], A[robot == r]) for r in (0, 1)])


if __name__ == "__main__":
    with kit.Lab(__doc__) as lab:
        main(lab)
