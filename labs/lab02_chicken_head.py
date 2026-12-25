"""Lab 2. Chicken head                                        after lecture 2, Robot Control and MDPs

Pick up a chicken and sway it about: its head stays where it was. Today you find out whether an arm with five joints can do
that with the tip of its gripper. A marker stands just past the tip, to keep everybody honest.

You need    an empty gripper, a marker that stands on its end (about 140 mm tall), a phone to film with. About 15 minutes
You write   jacobian() and keep_still(), about 7 lines
The idea    task space, the null space (joint moves the task never notices, 16:51 to 19:14) and the Jacobian (22:04)
"""
import numpy as np

import kit

TIP = np.array([260, 0, 90])  # mm: where the tip has to stay
GAP = 35  # mm from there to the marker
MARKER = TIP[0] + GAP + 9, 0, 18, 18, 140  # mm: its x and y on the desk, width, depth, height
STEP, PACE = .2, 25  # deg a step, deg a second


# ---- your part -------------------------------------------------------------------------------------------------------

def jacobian(tip, q):
    """What a small turn of each joint does to the tip. tip(q) says where the tip is, (3,) in mm, for joint angles q, (5,)
    in degrees. Return J (3, 5): column i is how far the tip goes in x, y and z when joint i turns by one degree and the
    others don't."""
    raise NotImplementedError


def keep_still(J, want):
    """want (5,) is a step the joints would like to take, in degrees. Return the nearest step, (5,), that leaves the tip where
    it is: want minus the part of it that moves the tip. np.linalg.pinv(J) runs J backwards: times a move of the tip in mm,
    it gives the smallest joint step that makes that move."""
    raise NotImplementedError


# ---- the lab ---------------------------------------------------------------------------------------------------------

def main(lab):
    global jacobian, keep_still
    A, B = lab.pose(*TIP, 70), lab.pose(*TIP, 0)
    jacobian = lab.yours(jacobian, worked_jacobian, (lab.tip, A), (lab.tip, B), close=.1)
    keep_still = lab.yours(keep_still, worked_keep_still, (jacobian(lab.tip, A), B - A), (jacobian(lab.tip, B), np.arange(5.)))

    lab.view.show(A)
    lab.view.dots("tip", TIP)
    ways = lab.bet(f"The tip of the gripper has to stay on the red dot, {TIP[0]} mm ahead of the shoulder's axis and {TIP[2]} mm up.\n"
                   "     In how many independent ways can the five joints still move?", "0 to 5", 0)
    lab.view.ghost("B", B)
    lab.say("\nTwo poses, both with the tip on the dot. A reaches over and points the gripper 70 degrees down. B, the ghost on\n"
            "the page, crouches and points it level.")
    far = lab.bet("Trip one: A to B in a straight line in joint angles, with the lecture's quintic for a soft start and stop. Every\n"
                  "     joint starts and arrives with the others. How far from the dot does the tip get on the way?", "mm", 5)
    own = lab.bet("Trip two: back to A and round again in small steps, each put through your keep_still(). How far from the dot\n"
                  "     does the tip get now, by the arm's own readings?", "mm", 0)
    falls = lab.bet(f"A marker stands {GAP} mm past the tip. How many of the two trips knock it over?", "0 to 2", 0)

    def trip(name, color, path, text):
        """The marker goes up and the arm takes the path: how far the tip got from the dot, and whether the marker fell."""
        marker(lab, True)
        lab.ready(f"{text}\n   Stand the marker two fingers ({GAP} mm) past the tip, straight out from the arm, as on the page. Then hands off.")
        done = lab.play(path + [lab.sag(q) for q in path])  # sag: the goals sit a little high, for the arm's weight
        off = stray(lab, done)
        lab.say(f"   At the farthest, the tip was {off:.0f} mm from the dot.")
        fell = lab.ask("Did the marker fall, y or n?", lambda bus: "n" if bus.m.geom("box0").contype else "y", ("y", "n")) == "y"
        marker(lab, not fell)
        lab.view.line(name, [lab.tip(q) for q in done], color)
        return off, fell

    lab.on()
    lab.grip(0, 3)  # slowly: it may be wide open
    lab.go(A)
    one, fell_one = trip("straight", (37, 125, 224), kit.smooth(A, B, 7), "Trip one, the straight line.")
    stops = (70, 0), (70, 40), (0, -90), (0, 0)  # deg down and deg round. For another dance: 0 to 70 down, -90 to 40 round, or a wrist camera pulls its cable out
    path = walk(lab, B, [lab.pose(*TIP, down, A + [0, 0, 0, 0, spin]) for down, spin in stops])
    two, fell_two = trip("yours", (244, 114, 48), path,
                         "Trip two, yours, and worth filming: it folds back to A, then spins the gripper, then does both at once.")
    planned = stray(lab, path)

    wrist, shoulder = walk(lab, B, [A]).T[[3, 1]]
    lab.view.plot("configuration space", wrist, {"straight": np.interp(wrist, [B[3], A[3]], [B[1], A[1]]), "yours": shoulder},
                  "wrist (deg)", "shoulder (deg)")
    lab.reveal([("ways to move with the tip on the dot", ways, 5 - np.linalg.matrix_rank(jacobian(lab.tip, A))),
                ("trip one: the tip got this far off, mm", far, round(one)),
                ("trip two: the tip got this far off, mm", own, round(two)),
                ("   of which the path itself", "", round(planned, 2)),
                ("trips that knocked the marker over", falls, fell_one + fell_two)])
    lab.say(f"""
What happened
  Trip one  Both ends were right, and halfway, at the average of the two, the tip was {one:.0f} mm off. In configuration space,
            where five joint angles are one point, the points with the tip on the dot form a curved sheet, like the skin of
            a globe. A straight line between two cities goes underground. The plot on the page shows two of the five axes.
  Trip two  A fresh Jacobian every {STEP} degrees, and a nudge back from the lecture's IK update (22:02), kept you on the
            sheet: on paper the tip is never more than {planned:.2f} mm off. The other {two:.0f} are the arm's. Gearboxes stick, so a joint
            stops up to a degree short of its goal (26:18). By eye it may be a few more, as the readings can't tell that a
            joint's zero is off. The jaw should miss the marker by 20 mm: if it fell, it stood too close or the desk shook.
  Two ways  Fold and spin: 5 joints, less the 3 numbers that say where the tip is. The lecture says 6 for the Franka (18:37),
            whose gripper has to keep its direction too. An arm can have joints to spare for one job and too few for another.""")
    lab.quiz(
        ("Now the gripper holds a full cup on that dot, and the cup has to stay upright. How many ways to move are left?",
         "None. Upright is 2 more numbers, its lean forwards and its lean sideways, and 3 + 2 uses up all 5 joints.", "18:50"),
        ("At B you find a small step that folds the arm with the tip still, and you repeat that same step. Does the tip stay?",
         "Not for long: 14 mm off once the wrist has turned 45 degrees. It's a straight line again, this time off the globe\n"
         "  into the sky. A Jacobian is only true where you took it.", "22:06"),
        ("You want the tip itself to go in a straight line. What do you interpolate?",
         "The tip's position, with inverse kinematics at every waypoint. A straight line in joint angles is a curve for the tip,\n"
         "  and the quintic only sets the speed along it.", "23:11"),
        ("When the marker falls, the arm doesn't notice. Is it going by the state, or by an observation?",
         "An observation. The marker is part of the state, and joint angles say nothing about it.", "33:40"))


def walk(lab, q, goals):
    """Joint angles from q to each goal in turn, a row for every tick, with the tip at TIP all the way. Each step heads for
    the goal, minus whatever would move the tip."""
    rows = []
    for goal in goals:
        leg = [q]
        while np.abs(goal - q).max() > STEP:
            J = jacobian(lab.tip, q)
            step = keep_still(J, goal - q)
            q = q + STEP * step / np.linalg.norm(step)
            q = q - .02 * J.T @ (lab.tip(q) - TIP)  # the lecture's IK update (22:02): straight steps leave a curve a little
            leg.append(q)
        # played back with the lecture's quintic for the timing
        rows += [leg[round(i)] for i in kit.smooth(0, len(leg) - 1, len(leg) * STEP / PACE)[:, 0]]
    return np.array(rows)


def stray(lab, rows):
    """The farthest the tip gets from the dot over these joint angles, by the arm's own maths (mm)."""
    return max(np.linalg.norm(lab.tip(q) - TIP) for q in rows)


def marker(lab, up):
    """Draws the marker, standing or lying. The simulated one is a box, which can't fall: at the first touch it's gone."""
    lab.view.box("marker", *(MARKER if up else (MARKER[0] + 70, 0, 140, 18, 18)))
    if lab.sim:
        box = lab.bus.m.geom("box0")
        box.contype = box.conaffinity = int(up)
        lab.bus.watch = lambda bus: bus.touching("box0") and marker(lab, False)


# ---- worked answers --------------------------------------------------------------------------------------------------

def worked_jacobian(tip, q):
    return np.array([tip(q + turn) - tip(q - turn) for turn in np.eye(5) / 2]).T


def worked_keep_still(J, want):
    return want - np.linalg.pinv(J) @ (J @ want)


if __name__ == "__main__":
    with kit.Lab(__doc__, boxes=[MARKER]) as lab:
        main(lab)
