"""Lab 6. Round the cup                                        after lecture 6, Generative Models for Robotics

You steer the arm past a paper cup, three times on the left and three times on the right. From those six drives it learns
to go alone, by flow matching, the way pi0 makes its actions (48:01). Each run starts from a random number, the noise, and
this time you pick it. Then you change how many steps it takes from noise to action, and find out what they are for.

You need    an empty paper cup about 9 cm tall, tape, a ruler. About 20 minutes
You write   target(), sample() and pairs(), 5 lines
The idea    straight lines from noise to data (43:52), Euler steps along the learned velocity (44:52), rectified flow (46:58)
"""
import numpy as np

import kit

CUP = 260  # mm ahead of the shoulder's axis
CLEAR = 14  # deg: turned less than this, the gripper touches the cup
DEG = 25  # the net counts turns in these, so its numbers are about the size of the noise


# ---- your part -------------------------------------------------------------------------------------------------------
# The policy decides one number, how far the shoulder turns on the way out. It makes it from a random one, the noise.

def target(demo, noise, t):
    """What the net learns from. demo: n turns you showed it. noise: n random numbers. t: n flow times, from 0 at the noise
    to 1 at the demo. Return two arrays of n: the points at time t on the straight lines from noise to demo, which the net
    gets to see, and the velocities along those lines, which are what it should answer."""
    raise NotImplementedError


def sample(net, x, steps):
    """The policy. x: n noises. net(x, t) gives the n velocities at x, for one t. Follow them from t = 0 to 1 in `steps`
    equal Euler steps, each straight on with the velocity at its start, and return where you end up."""
    raise NotImplementedError


def pairs(net, noise):
    """Rectified flow. net learned from these n noises, each paired with all six of your drives. Now it learns once more,
    from the same noises. Return the (demo, noise) that target() gets this time. If you need to sample, use 50 steps."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global target, sample, pairs
    rng = np.random.default_rng(lab.args.seed)
    noise, many = rng.standard_normal(4000), rng.standard_normal(2000)  # to learn from, and to test on at the end
    def x_plus_t(x, t): return x + t  # stands in for a net
    a, b = np.array([4., 8, 8]), np.array([0., 4, -4])
    target = lab.yours(target, worked_target, (a, b, np.array([.25, .5, 1])))
    sample = lab.yours(sample, worked_sample, (x_plus_t, b, 1), (x_plus_t, b, 10))
    pairs = lab.yours(pairs, worked_pairs, (x_plus_t, b))

    lab.view.box("cup", CUP, 0, 70, 70, 95, (240, 240, 235), .6)
    lab.ready(f"Mark a spot with tape, {CUP} mm straight ahead of the shoulder's turning axis. The cup will stand there.\n"
              "   Empty the gripper, and clear the desk for 40 cm ahead of the arm and to both sides.")
    lab.say("\nThe cup is straight ahead, and the arm drives out by itself. The policy only decides how far the shoulder turns, and it\n"
            "makes that number from the noise. First you steer it past the cup six times, about 30 deg to the left or to the right.\n"
            "Then it goes alone, three times, and for each run you pick a noise to get it past the cup.")
    bets = [lab.bet(*b) for b in (("With 1 step from noise to action, how many of those 3 runs hit the cup?", "", 1),
                                  ("How far apart do the 3 end, leftmost to rightmost, 0 to 60?", "deg", 40),
                                  ("The same 3 noises with 10 steps: how many hit it?", "", 0),
                                  ("It learns again, from your pairs(). The same 3 noises with 1 step: how many hit it?", "", 2))]

    lab.on()
    lab.grip(3)  # nearly shut, so it is narrow
    near, far = (lab.pose(r, 0, 30, 60) for r in (150, 300))
    ahead = np.array([q + lab.sag(q) for q in kit.smooth(near, far, 5)]) * [0, 1, 1, 1, 1]  # the drive out, without a turn
    lab.go(near)
    lab.say("\nStand the cup on its mark. Six times the arm drives out while you hold the gripper and push it sideways, past the cup\n"
            "with a hand's width to spare. Push as soon as it moves: the cup is 3 seconds away. When it stops, let go, and it comes\n"
            "back alone. If the cup falls, stand it up and carry on: only how far you turned it counts.")
    demos = np.array([steer(lab, ahead, k, rng) for k in range(6)]) / DEG
    lab.say("\nYou turned it", *(f"{x:+.0f}" for x in demos * DEG), "deg (plus is right). Those six numbers are all it learns from.")
    first = train(np.tile(demos, len(noise)), np.repeat(noise, 6))  # every noise with every drive
    picks = []  # your three noises

    def runs(name, net, steps):
        """The policy on the arm, once from each of your picks. Returns how many runs hit the cup, and their turns (deg)."""
        flows, hits = [], 0
        for k in range(3):
            if k == len(picks):  # the first time, you pick each one just before its run
                picks.append(np.clip(lab.bet(f"Run {k + 1} of 3. Which noise gets it past the cup?", "-2 to 2", rng.uniform(-2, 2)), -2, 2))
            seen = []  # x at every step
            end = sample(lambda x, t: seen.append(x.copy()) or net(x, t), np.array([picks[k]]), steps)
            flows.append(np.concatenate([*seen, end]) * DEG)
            hits += drive(lab, ahead, picks[k], flows[k][-1])
        lab.view.plot(name, np.linspace(0, 1, steps + 1), {f"noise {z:+.2f}": x for z, x in zip(picks, flows)}, "flow time", "turn, deg")
        return hits, np.array([x[-1] for x in flows])

    lab.say("\nNow it goes alone, with 1 step. Stand the cup on its mark and take your hands off: when you enter a noise, it sets off.")
    hits1, turns1 = runs("1 step", first, 1)
    lab.ready("Cup on its mark, hands off. The same net and the same noises, but 10 steps, as many as pi0 takes.", "Enter, and it sets off.")
    hits10, turns10 = runs("10 steps", first, 10)
    again = train(*pairs(first, noise))
    lab.ready("Cup on its mark, hands off. It has learned again, from your pairs(). The same noises, 1 step.", "Enter, and it sets off.")
    hits_again, turns_again = runs("1 step after pairs()", again, 1)

    lab.reveal([("1 step, runs that hit", bets[0], hits1), ("1 step, leftmost to rightmost, deg", bets[1], np.ptp(turns1).round()),
                ("10 steps, runs that hit", bets[2], hits10), ("1 step after pairs(), runs that hit", bets[3], hits_again)])
    steps = 1, 2, 3, 5, 10, 50
    share = lambda net: [f"{100 * np.mean(np.abs(sample(net, many, n) * DEG) < CLEAR):.0f}" for n in steps]
    lab.reveal([("first training", *share(first)), ("after pairs()", *share(again))], ("% of 2,000 random noises that hit, by steps", *map(str, steps)))
    lab.say(f"""
What happened. The page has every path (red ones hit) and plots of each turn, on its way from noise (0) to action (1).
  1 step     Each training line is straight, but every noise had six, one to each of your drives. At t = 0 the net can't tell
             them apart, and with a squared error its best answer is their average: your average drive minus the noise. One
             full step adds that to the noise, whatever you picked, and only your average drive is left. That is {abs(demos.mean() * DEG):.0f} deg from
             straight ahead, and clearing the cup takes about {CLEAR}. This is the averaging policy that hits the tree (01:34).
  10 steps   The first step goes a tenth of the way, so most of your noise survives. Of the lines that pass there, a few more
             end on its side, so the next average leans that way, the path bends (46:27), and the noise picks the side.
  pairs()    The same net, loss and noises, but each noise has one partner now, the turn the flow took it to. One line for
             each noise leaves nothing to average, and {(turns10 * turns_again > 0).sum()} of 3 took the side that 10 steps took. A noise near 0 can still hit,
             here and with 10 steps: it starts on the border between left and right.""")
    lab.quiz(
        ("Say you had passed the cup 4 times on the left and twice on the right, always at 30 deg. Where do 1 step and 10 steps go now?",
         "1 step goes 10 deg left and still hits the cup. 10 steps go round it, about 2 runs in 3 on the left, so they copy the odds as well.", "01:34"),
        ("DDPM adds fresh noise at each step, or its samples pile up. DDIM adds none, and they don't. Why?",
         "It puts back just enough of the noise it predicted. DDPM pulls the samples together twice as hard, so fresh noise has to spread them.", "35:04"),
        ("A VAE learned your six drives, and left and right are two clumps in its code z. You draw a z between them. Where does the arm go?",
         "The decoder never saw such a z, so it makes something up. Probably something between left and right, where the cup is.", "14:59"))


def steer(lab, ahead, k, rng):
    """The arm drives out while its shoulder goes wherever you push it, then back. Returns how far you turned it (deg)."""
    side, sign = ("right", 1) if k % 2 else ("left", -1)
    lab.ready(f"Drive {k + 1} of 6. Take hold of the gripper, and pass the cup on the arm's {side}.", "Enter, and it sets off.")
    if lab.sim:  # somebody a bit late and shaky, who turns it 25 to 36 deg in 1.5 s and lets go once it has stopped
        turn, began = sign * rng.uniform(25, 36), lab.bus.t + rng.uniform(.2, .8)
        want = lambda t: turn * np.clip((t - began) / 1.5, 0, 1) + np.sin(9 * t)
        lab.bus.hand = lambda t, q: [np.clip(want(t) - q[0], -3, 3) * (t < began + 5.6), 0, 0, 0, 0]
    path, now = ahead.copy(), 0
    for row in path:
        row[0] = now  # the shoulder's goal is where it was a moment ago, so it gives way
        now += np.clip(lab.play(row)[0, 0] - now, -1.5, 1.5)  # 75 deg/s at most, so that play() accepts the way back
    lab.view.line(f"drive {k + 1}", [lab.tip(q) for q in path], (150, 150, 160))
    lab.wait(1.5)
    lab.play(path[::-1])
    if now * sign < CLEAR:
        lab.say(f"   That ended at {round(now):+d} deg (plus is right), which doesn't pass the cup on the {side}. Once more.")
        return steer(lab, ahead, k, rng)
    return now


def drive(lab, ahead, noise, turn):
    """Out, turning this far (deg) before the cup, and back. Returns whether it hit."""
    path = ahead + turn * np.r_[kit.smooth(0, 1, 2.5), np.ones((125, 1))] * [1, 0, 0, 0, 0]
    went = lab.play(path, each=lambda *_: lab.sim and lab.bus.touching("box0") > 0)  # the simulated cup can't fall: stop at it
    lab.play(path[len(went) - 1::-1])
    hit = len(went) < len(path) if lab.sim else lab.ask("Cup back on its mark, hands off, then answer: did it hit, y or n?", "", ("y", "n")) == "y"
    lab.view.line(f"run {noise:+.2f} to {turn:+.1f}", [lab.tip(q) for q in went], (230, 70, 60) if hit else (0, 184, 148))
    lab.say(f"   noise {noise:+.2f} became {round(turn):+d} deg: {'hit the cup' if hit else 'went round it'}")
    return hit


def train(demo, noise):
    """A small network that learns your target(). demo[i] and noise[i] are a pair. Its 300 neurons have random input weights,
    and least squares finds the output weights, as fit() did in lab 1."""
    rng = np.random.default_rng(0)
    A, b = rng.normal(size=(2, 300)), rng.normal(size=300)
    neurons = lambda x, t: np.maximum(np.c_[x, np.full(len(x), t)] @ A + b, 0)
    t = rng.random(len(noise)) ** 3  # more often near the noise, as pi0 does (48:32)
    x, v = target(demo, noise, t)
    H = neurons(x, t)
    W = np.linalg.solve(H.T @ H + .1 * np.eye(300), H.T @ v)  # the .1 keeps the weights small, and the answers smooth
    return lambda x, t: neurons(x, t) @ W


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_target(demo, noise, t):
    return (1 - t) * noise + t * demo, demo - noise


def worked_sample(net, x, steps):
    for i in range(steps):
        x = x + net(x, i / steps) / steps
    return x


def worked_pairs(net, noise):
    return sample(net, noise, 50), noise


if __name__ == "__main__":
    with kit.Lab(__doc__, boxes=[(CUP, 0, 70, 70, 95)]) as lab:
        main(lab)
