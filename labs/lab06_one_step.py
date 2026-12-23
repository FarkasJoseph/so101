"""Lab 6. Round the cup                                        after lecture 6, Generative Models for Robotics

You steer the arm past a paper cup, three times on the left and three times on the right. From those six drives it learns
to go alone, by flow matching, the way pi0 makes its actions (48:01). Then you change one number in it, how many steps it
takes from noise to action, and see what that does to the cup.

You need    an empty paper cup about 9 cm tall, tape, a ruler. About 20 minutes
You write   target(), sample() and pairs(), 5 lines
The idea    flow matching: straight lines from noise to data, Euler steps to follow them (43:52), and rectified flow (46:58)
"""
import numpy as np
import torch
from torch import nn

import kit

CUP = 260  # mm ahead of the shoulder's axis
CLEAR = 14  # deg: turned less than this, the gripper touches the cup
DEG = 25  # the net counts turns in these, so its numbers are about the size of the noise


# ---- your part -------------------------------------------------------------------------------------------------------
# The policy decides one number: how far the shoulder turns on the way out. It starts from a random one, the noise.

def target(demo, noise, t):
    """What the net learns from. demo: n turns you showed it. noise: n random numbers. t: n flow times, from 0 at the noise
    to 1 at the demo. Return two arrays of n: the points at time t on the straight lines from noise to demo, which the net
    gets to see, and the velocities along those lines, which are what it should answer."""
    raise NotImplementedError


def sample(net, x, steps):
    """The policy. x: n noises. net(x, t) gives the n velocities at x, for one t. Follow them from t = 0 to 1 in `steps`
    equal Euler steps and return where you end up. (Write x = x + ..., because x += ... changes the noise too.)"""
    raise NotImplementedError


def pairs(net, noise):
    """Rectified flow. net learned from these n noises, each with a demo picked at random. Now it learns once more, from
    the same noises. Return the (demo, noise) that target() gets this time. If you need to sample, use 50 steps."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global target, sample, pairs
    rng = np.random.default_rng(lab.args.seed)
    start, noise, many = (rng.standard_normal(n) for n in (6, 20000, 2000))  # for the arm's runs, to learn from, for imagined runs
    def x_plus_t(x, t): return x + t  # stands in for a net
    a, b = np.array([4., 8, 8]), np.array([0., 4, -4])
    target = lab.yours(target, worked_target, (a, b, np.array([.25, .5, 1])))
    sample = lab.yours(sample, worked_sample, (x_plus_t, b, 1), (x_plus_t, b, 4))
    pairs = lab.yours(pairs, worked_pairs, (x_plus_t, b))

    lab.ready(f"Mark a spot with tape, {CUP} mm straight ahead of the shoulder's turning axis. The cup will stand there.\n"
              "   Empty the gripper, and clear the desk for 35 cm ahead of the arm and to both sides.")
    lab.say("\nThe arm drives out by itself, always the same way, and the cup is straight ahead. The policy only decides how far the\n"
            "shoulder turns. Your own drives will end about 30 deg to the left or to the right.")
    bets = [lab.bet(*b) for b in (("With 1 step from noise to action, how many of 3 runs hit the cup?", "", 1),
                                  ("How far apart do those 3 end, the leftmost from the rightmost?", "deg", 40),
                                  ("With 10 steps, how many of 6 runs hit it?", "", 0),
                                  ("Then it learns again, from your pairs(). With 1 step, how many of 4 runs hit it?", "", 2))]

    lab.on()
    lab.grip(3)  # nearly shut, so it is narrow
    near, far = (lab.pose(r, 0, 30, 60) for r in (150, 300))
    ahead = np.array([q + lab.sag(q) for q in kit.smooth(near, far, 5)]) * [0, 1, 1, 1, 1]  # the drive out, without a turn
    lab.go(near)
    lab.view.box("cup", CUP, 0, 70, 70, 95, (240, 240, 235), .6)
    lab.say("\nStand the cup on its mark and take hold of the gripper. Six times the arm drives out by itself, and you push it\n"
            "sideways, so that it passes the cup a hand's width away. Start at once. When it stops, let go: it comes back alone.")
    demos = np.array([steer(lab, ahead, k, rng) for k in range(6)]) / DEG

    def runs(n, name, net, steps):
        """The policy on the arm, from the first n of the same 6 noises: how many hit the cup, and their turns (deg)."""
        lab.ready(f"Cup on its mark, hands off. {n} runs with {name}.")
        seen = []  # x at every step, to plot below
        end = sample(lambda x, t: seen.append(x) or net(x, t), start[:n], steps)
        hits = sum(drive(lab, ahead, *run) for run in zip(start, end * DEG))
        flow = {f"noise {z:+.2f}": x for z, x in zip(start[:5], np.array([*seen, end]).T * DEG)}
        lab.view.plot(name, np.linspace(0, 1, steps + 1), flow, "flow time", "turn, deg")
        return hits, end * DEG

    lab.say("\nYou turned it", *(f"{x:+.0f}" for x in demos * DEG), "deg (plus is right). Now it learns from that, for a few seconds.")
    first = train(demos[rng.integers(6, size=len(noise))], noise)
    hits1, turns1 = runs(3, "1 step", first, 1)
    hits10, turns10 = runs(6, "10 steps", first, 10)
    lab.say("\nIt learns again, from your pairs().")
    again = train(*pairs(first, noise))
    hits_again, turns_again = runs(4, "1 step after pairs()", again, 1)

    lab.reveal([("1 step, hits in 3 runs", bets[0], hits1), ("1 step, leftmost to rightmost, deg", bets[1], np.ptp(turns1).round()),
                ("10 steps, hits in 6 runs", bets[2], hits10), ("1 step after pairs(), hits in 4 runs", bets[3], hits_again)])
    steps = 1, 2, 3, 5, 10, 50
    share = lambda net: [f"{100 * np.mean(np.abs(sample(net, many, n) * DEG) < CLEAR):.0f}" for n in steps]
    lab.reveal([("first training", *share(first)), ("after pairs()", *share(again))],
               ("% of 2,000 imagined runs that hit, by steps", *map(str, steps)))
    lab.say(f"""
What happened. The plots on the page show each run's turn, from noise (0) to action (1).
  1 step     On paper it lands on a drive, since noise + (demo - noise) = demo. But at t = 0 the net sees only the noise,
             which doesn't say which drive. Its best guess is the average drive minus the noise, so one full step takes any
             noise to the average of left and right, {abs(demos.mean() * DEG):.0f} deg from straight ahead. The gripper needs about {CLEAR} to clear the
             cup. The lecture hits its tree the same way (01:34).
  10 steps   As many as pi0 takes. The first goes a tenth of the way and keeps most of the noise. The point it gets to says
             a little about the side, so the next average leans that way, and so on. {(turns10 < 0).sum()} of 6 went left.
  pairs()    The net, the loss and the noises are as before. But each noise has one partner now, the turn the flow took it
             to, so the first step already points to one side: {(turns10[:4] * turns_again > 0).sum()} of 4 runs took the one that 10 steps took. The few
             that still hit start from noises on the border between left and right.""")
    lab.quiz(
        ("Say you had passed the cup 4 times on the left and twice on the right, always at 30 deg. Where do 1 step and 10 steps go now?",
         "1 step goes 10 deg left and still hits the cup. 10 steps go round it, about 2 runs in 3 on the left. They copy the odds too.", "01:34"),
        ("Straight lines need few steps, says the lecture (45:24), and the training lines are straight. Why did the 10-step paths bend?",
         "The lines cross. At a crossing the net can only give their average, and that changes as it moves along.", "46:27"),
        ("DDPM adds fresh noise at each step, or its samples pile up. DDIM adds none, and they don't. Why?",
         "It takes a different step. It guesses the clean sample, then puts the predicted noise back, only less of it.", "35:04"),
        ("A VAE learned your six drives, left and right in two clumps of z. You draw a z between the clumps. Where does the arm go?",
         "The decoder never saw such a z, so it makes something up. Probably something between left and right, where the cup is.", "14:59"))


def steer(lab, ahead, k, rng):
    """The arm drives out while its shoulder goes wherever you push it, then back. Returns how far you turned it (deg)."""
    lab.ready(f"Drive {k + 1} of 6, past the cup on the arm's {'right' if k % 2 else 'left'}. It sets off when you press Enter.")
    if lab.sim:  # somebody who turns it 25 to 36 deg in the first 2 seconds, and lets go after 6
        turn, began = (k % 2 * 2 - 1) * rng.uniform(25, 36), lab.bus.t
        lab.bus.hand = lambda t, q: (t < began + 6) * np.clip([turn * min(1, (t - began) / 2) - q[0], 0, 0, 0, 0], -3, 3)
    path, now = ahead.copy(), 0
    for row in path:
        row[0] = now  # the shoulder's goal is where it was a moment ago, so it gives way
        now += np.clip(lab.play(row)[0, 0] - now, -1.5, 1.5)
    lab.wait(1.5)
    lab.play(path[::-1])
    return now


def drive(lab, ahead, noise, turn):
    """Out, turning this far (deg) before the cup, and back. Returns whether it hit."""
    path = ahead + turn * np.r_[kit.smooth(0, 1, 2.5), np.ones((125, 1))] * [1, 0, 0, 0, 0]
    went = lab.play(path, each=lambda *_: lab.sim and lab.bus.touching("box0") > 0)  # the simulated cup can't fall: stop at it
    lab.play(path[len(went) - 1::-1])
    hit = len(went) < len(path) if lab.sim else lab.ask("Stand the cup on its mark, hands off. Then: did it hit, y or n?", "", ("y", "n")) == "y"
    lab.say(f"   noise {noise:+.2f} became {round(turn):+d} deg: {'hit' if hit else 'missed'}")
    return hit


def train(demo, noise):
    """A small network that learns your target() for a few seconds. demo[i] and noise[i] are a pair."""
    torch.manual_seed(0)
    torch.set_num_threads(4)
    net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1), nn.Flatten(0)).double()
    adam, rng = torch.optim.Adam(net.parameters()), np.random.default_rng(0)
    for k in range(1500):
        adam.param_groups[0]["lr"] = .01 * (1 - k / 1500)  # slower and slower, so that it settles
        i, t = rng.integers(len(demo), size=512), rng.random(512) ** 2  # more often near the noise, as pi0 does (48:32)
        x, v = target(demo[i], noise[i], t)
        adam.zero_grad()
        ((net(torch.tensor(np.c_[x, t])) - torch.tensor(v)) ** 2).mean().backward()
        adam.step()
    return lambda x, t: net(torch.tensor(np.c_[x, np.full(len(x), t)])).detach().numpy()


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
