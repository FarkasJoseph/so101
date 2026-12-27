"""Makes lessons for touch.py on bench.py's simulated desk, and examines what it has learnt there:

    uv run --project vla vla/lessons.py make sim_touch --minutes 40            the teacher at work, also from states that it would never get into by itself
    uv run --project vla vla/lessons.py make sim_touch2 --policy vla/runs/sim_touch --minutes 40    the policy at work, and what the teacher would have done instead
    uv run --project vla vla/lessons.py exam --policy vla/runs/sim_touch       how often it does it, side by side with the moves written by hand

Two of these at once, with another --part each, is as much as my laptop should do beside a training.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

import bench
import skills.gripper
import teacher
from bench import OPEN, pitch
from hands import WIDEST, Bumped, Hands, Held, Refused
from skills.gripper import Gripper
from teacher import TICK, Scene, goal

HERE = Path(__file__).parent
EVERY, MOST = 3, dict(grip=95, stand=110)  # ticks from one lesson to the next, and at most for a try
AGAIN = 5  # ticks that a plan is good for: then the policy looks again. When that drives there are only pictures for its plans: they take most of the time
TRIES = 25  # at one desk, before the next one is built


def feel(kin, now, told, before, skill, along, about):
    """What the policy knows besides the pictures: where the joints are, how far they are behind what they were told and how that has just changed, the hand's height and
    reach, which skill it is, how far beyond a block's middle to take it (mm), and about how big the block is."""
    tip, _ = kin.fk(now[:5])
    roll = np.radians(now[4])
    return np.r_[now, told - now, told - before, tip[2], np.hypot(*tip[:2]), pitch(kin, now), np.sin(roll), np.cos(roll), skill == "stand", along, about].astype(np.float32)


def pending(b, past, late):
    """What the hand has been told and hasn't done yet: mm across, along and up, deg of pitch and roll."""
    (now, old), kin = (past[-1], past[-1 - late]), b.kin
    was = kin.fk(old[:5])[0].copy()
    far, x = kin.fk(now[:5])[0] - was, kin.d.xmat[kin.gripper].reshape(3, 3)[:, 0]
    u = x[:2] / np.hypot(*x[:2])
    return np.r_[far[:2] @ u, far[1] * u[0] - far[0] * u[1], far[2], pitch(kin, now) - pitch(kin, old), now[4] - old[4]]


class Teach:
    """The teacher at the wheel. rng: now and then it is made to see things where they aren't, and so gets into trouble that it has to find its way out of."""

    def __init__(self, b, rng=None):
        self.b, self.until, self.off = b, 0, np.zeros(6)
        if rng is not None and rng.random() < .55:
            self.until, self.off = rng.integers(8, 70), rng.normal(0, 1, 6) * [5, 5, 2.5, 2.5, 5, 3]
            if b.skill == "grip" and rng.random() < .25:
                self.off[:2] *= 5  # so far off that it shuts the jaws on nothing

    def __call__(self, t, scene, *_):
        if t < self.until:
            s, (x, y, z, lean, turn, side) = scene, self.off
            s.at = s.at + [x, y, 0]
            s.low, s.tip = s.low + z * (s.skill == "stand"), s.tip + [0, 0, z * (s.skill == "grip")]
            s.lean, s.turn, s.sideways = s.lean + lean, s.turn + turn, s.sideways + side * (s.skill == "stand")
        return teacher.chunk(scene)


def attempt(b, rng, drive, shows=None, bumps=0., film=None, every=EVERY):
    """One try from where bench.begin() has set it up. drive(tick, scene, pictures, numbers): rows as teacher.chunk() has them. shows: a list that gets what is to be learnt from
    this: (pictures, numbers, what the teacher would do, how the block really is). bumps: how often in a tick something pushes the hand off its way. every: ticks from one picture to the next, 0 for none.
    Returns whether it went well."""
    late, lag = int(rng.integers(1, 4)), max(1, round(b.late / TICK))
    past, seen, plan, k, home, rests, left = [b.told.copy()] * 12, [], None, 0, 0, 0, None
    jolt = np.zeros(6), 0
    for t in range(MOST[b.skill]):
        if every and ((t + late) % every == 0 or plan is None):
            seen.append((t + late if t else 0, b.look()))  # the cameras are that much behind
            if film is not None:
                film.append((t * TICK, np.hstack(seen[-1][1])))
        fresh = [im for due, im in seen if due <= t]
        now = b.joints() + rng.normal(0, .05, 6)
        numbers, tip = feel(b.kin, now, past[-1], past[-4], b.skill, b.along, b.about), b.kin.fk(now[:5])[0].copy()
        if shows is not None and any(due == t for due, _ in seen):
            scene = Scene(b, pending(b, past, lag))
            shows.append((fresh[-1], numbers, teacher.chunk(scene), scene.truth()))
        if plan is None or k == AGAIN:
            plan, k, base = drive(t, Scene(b, pending(b, past, lag)), fresh[-1] if fresh else None, numbers), 0, b.told.copy()
        to = goal(b.kin, plan[k], base)
        if rng.random() < bumps:
            jolt = rng.normal(0, 1, 6) * [3, 3, 2, 1.5, 2, 0], rng.integers(1, 4)
        if jolt[1]:
            to, base = goal(b.kin, np.r_[jolt[0][:5], to[5]], to), goal(b.kin, np.r_[jolt[0][:5], base[5]], base)
            jolt = jolt[0], jolt[1] - 1
        b.tell(to)
        past, seen, k = [*past[1:], b.told.copy()], seen[-3:], k + 1
        left = tip if left is None and b.told[5] > bench.SHUTS else left
        home = home + 1 if over(b.skill, now, b.told, tip, left) else 0
        rests = rests + 1 if keeps(b.skill, plan) else 0
        if home > 5 or rests > 15:
            break
    ok = b.well()
    if film is not None:
        film.append((t * TICK + .5, np.hstack(b.look())))
    return ok


def sheet(film, says):
    """Twelve moments of a try, three in a row, each as the policy saw it: from the wrist and from the side."""
    cells = []
    for i in np.linspace(0, len(film) - 1, 12).round().astype(int):
        im = film[i][1].copy()
        for color, thick in (((0, 0, 0), 3), ((0, 235, 255), 1)):
            cv2.putText(im, f"{film[i][0]:.1f} s" + says * int(i == len(film) - 1), (6, 18), 0, .5, color, thick, cv2.LINE_AA)
        cells.append(cv2.copyMakeBorder(im, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return np.vstack([np.hstack(cells[k:k + 3]) for k in range(0, 12, 3)])


def over(skill, now, told, tip, left):
    """Whether the skill has come to its end, by what the arm itself knows. tip: where it believes its fingertip to be. left: where that was when it let go, or None."""
    if skill == "grip":
        return told[5] <= bench.SHUTS and now[5] > 8 and tip[2] > teacher.UP - 12
    return left is not None and np.linalg.norm(tip - left) > bench.FAR - 15


def keeps(skill, plan):
    """Whether it means to go on holding what it holds, over the desk: it can't bring that upright there."""
    return skill == "stand" and plan[:, 5].max() <= bench.SHUTS and np.abs(plan[:, :5]).max() < 1.5


class ByHand:
    """The same skills as they are written by hand: agent/moves/lift_flat.py, and the end of agent/moves/stand_up.py. They go by where the cameras saw the block, and then don't look."""

    def __init__(self, b, off):
        """off: how far from there it really lies (mm)."""
        self.b, was = b, dict(b.goal)
        skills.gripper.time = b.clock
        self.hands = hands = Hands(b, b.kin, b.clock)
        b.kin.lo[4], b.kin.hi[4], b.kin.hi[0] = -135, 50, 65
        b.goal, hands.pace, hands.bend, hands.grip = was, 1.5, 4, Gripper(b)  # it goes on holding what it holds
        if b.skill == "stand":
            hands.held = Held(hands.width(), 0, True)
        self.world = dict(np=np, reach=self.reach, sink=self.sink, jaws=self.jaws, hangs=hands.hangs, closer=lambda thing: thing)
        self.off = off

    def reach(self, x, y, z, tilt=0, roll=-90):
        hands = self.hands
        wide = max(0, hands.width())
        hands.run(hands.reach(hands.path(hands.here(), hands.pose((x, y), z, hands.tilted((x, y), tilt, roll, wide), roll, wide))))

    def sink(self, z=0, tilt=None):
        return round(self.hands.run(self.hands.sink(z, tilt)))

    def jaws(self, mm, gently=False, thin=False):
        hands = self.hands
        if mm:
            hands.run(hands.jaw(max(mm, min(hands.width() + 6, WIDEST)) if hands.holding() else mm))
            hands.held = None
            return mm
        hands.run(hands.clamp(gently, thin))
        return round(hands.holding().wide) if hands.holding() else 0

    def grip(self):
        b, rng = self.b, self.b.dice
        (x, y, _), B = b.lies()
        exec((HERE.parent / "agent" / "moves" / "lift_flat.py").read_text("utf-8"), self.world)
        self.world["lift_flat"](dict(x=x + self.off[0], y=y + self.off[1], turn=np.degrees(np.arctan2(B[1, 0], B[0, 0])) % 180 + rng.normal(0, 2), long=b.about[0], wide=b.about[1], high=b.about[2]))

    def stand(self, looks=False):
        """looks: as the brain does it since 27 December. Once the block is down it measures in the side camera's picture how far it leans, turns the hand by that and sets it down
        again. By films of the real arm that is right to 2 deg in 4 of 5 cases, and here it is the truth with such an error."""
        hands, (long, wide, _), rng = self.hands, self.b.about, self.b.dice
        x, y = (hands.tip() + (hands.width() / 2 + OPEN) * hands.turn()[:, 0])[:2]
        want, level = long / 2 + max(0, 41.5 - long / 2) - 4, 90
        low = self.sink(want)
        lean = Scene(self.b).lean + rng.normal(0, 1.5 if rng.random() < .8 else 5) if looks else 0
        if abs(lean) > 2:
            try:
                self.reach(x, y, low + 8, 90 + lean)
                level, low = 90 + lean, self.sink(want)
            except Refused:
                pass  # the wrist can't bend that far
        self.jaws(wide + 15)
        self.reach(x, y, low + 1, level)
        for back in (max(np.hypot(x, y) - 14, 275) / np.hypot(x, y), 1):  # if the hand can't get any nearer, straight up
            try:
                self.reach(x * back, y * back, low + 1, level)
                return self.reach(x * back, y * back, 110, level)
            except Refused:
                pass

    def look(self):
        self.stand(looks=True)


BY_HAND = HERE / "runs" / "sim_hand"
CASES = {"normal": dict(askew=0), "4 mm higher than it believes": dict(askew=0, high=4), "cameras 8 mm off": dict(askew=0, cameras=8), "held 8 deg askew": dict(askew=8)}


def exam(args):
    """The same unseen tries for the policy, the moves written by hand and the teacher. One line for each try goes to runs/NAME/exam_PART.jsonl; tally() counts them. What isn't
    the policy's goes to BY_HAND, for that is the same for any policy."""
    out = args.policy or BY_HAND
    out.mkdir(parents=True, exist_ok=True)
    policy = None
    if args.policy:
        import touch
        policy = touch.Driver(args.policy, args.threads)
    had = {(r["who"], r["skill"], r["case"], r["desk"], r["n"]) for r in noted(out)}  # it goes on from there after a stop
    with open(out / f"exam_{args.part}.jsonl", "a", buffering=1) as notes:
        for desk in range(args.part, 10 ** 6, args.parts):
            if desk * 10 >= args.tries:
                break
            wait(args.spare)
            b = bench.Bench(np.random.default_rng([99, desk]))
            for skill in args.skills.split(","):
                for name, case in CASES.items():
                    if skill == "grip" and "askew" in name:
                        continue
                    for n in range(10):
                        for who in args.who.split(","):
                            if (who, skill, name, desk, n) in had or who == "look" and skill == "grip":
                                continue
                            rng, tries = np.random.default_rng([77, desk, n, *map(ord, skill + name)]), 0
                            while not b.begin(skill, rng, along=0, calm=True, **case):
                                tries += 1
                            began, why = b.t, ""
                            if who in ("hand", "look"):
                                off = rng.normal(0, 1.5, 2)
                                if "cameras" in case:
                                    off += case["cameras"] * (v := rng.normal(size=2)) / np.hypot(*v)
                                try:
                                    getattr(ByHand(b, off), who if who == "look" else skill)()
                                except (Exception, Bumped) as e:
                                    why = f"{type(e).__name__}: {e}"[:90]
                                ok = b.well(still=True)
                            elif who == "arm":
                                hands = ByHand(b, None).hands
                                driver = touch.Policy(args.policy, hands, None, policy.net)
                                driver.pictures = b.look
                                try:
                                    hands.run(driver.do(skill, about=b.about))
                                except (Exception, Bumped) as e:
                                    why = f"{type(e).__name__}: {e}"[:90]
                                ok = b.well(still=True)
                            else:
                                film = [] if who == "policy" else None
                                ok = attempt(b, rng, policy if who == "policy" else Teach(b), every=AGAIN if who == "policy" else 0, film=film)
                            kept = bool(skill == "stand" and not ok and b.told[5] == bench.SHUT and len(b.touching()) == 2)
                            if who == "policy":
                                kind = "went well" if ok else "kept it" if kept else "failed"
                                name_ = f"{skill} {name} {kind}".replace(" ", "_")
                                if len([*out.glob(f"{name_}_*.jpg")]) < args.films:
                                    cv2.imwrite(str(out / f"{name_}_{desk}_{n}.jpg"), sheet(film, ", it " + kind))
                            at, B = b.lies()
                            aside = abs((b.tip() - at) @ B[:, 0]) if skill == "grip" else 0  # how far from its middle it holds it
                            notes.write(json.dumps(dict(who=who, skill=skill, case=name, desk=desk, n=n, ok=bool(ok), kept=kept, s=round(b.t - began, 1), aside=round(float(aside), 1), why=why)) + "\n")
            b.close()
    tally(out)


def wait(spare):
    """Until so many GB of memory are free: something else may need them more."""
    while psutil.virtual_memory().available < spare * 2 ** 30:
        time.sleep(10)


def noted(out):
    return [json.loads(line) for f in sorted(out.glob("exam_*.jsonl")) for line in f.read_text().splitlines()]


def tally(out):
    """How often each of them did it, in each case."""
    rows = noted(out) + (noted(BY_HAND) if out.resolve() != BY_HAND.resolve() else [])
    for skill, case in sorted({(r["skill"], r["case"]) for r in rows}):
        for who in ("policy", "arm", "hand", "look", "teacher"):
            some = [r for r in rows if (r["skill"], r["case"], r["who"]) == (skill, case, who)]
            if some:
                kept = sum(r.get("kept", False) for r in some)
                print(f"{skill:6} {case:30} {who:8} {sum(r['ok'] for r in some):4} of {len(some):4}   {np.median([r['s'] for r in some]):.1f} s" +
                      f", {np.median([r['aside'] for r in some if r['ok']] or [0]):.1f} mm off its middle" * (skill == "grip") + f", and kept {kept} in the hand" * (kept > 0), flush=True)


def make(args):
    """Lessons until the time is up, in parts of two desks each."""
    out, end, n = HERE / "recordings" / args.name, time.time() + 60 * args.minutes, 0
    out.mkdir(parents=True, exist_ok=True)
    policy = None
    if args.policy:
        import touch
        policy = touch.Driver(args.policy, args.threads)
    done = {s: [0, 0] for s in MOST}
    while time.time() < end and sum(f.stat().st_size for f in out.iterdir()) < args.gb * 1e9:
        part = f"{args.part}_{len([*out.glob(f'{args.part}_*.npz')]):04d}"
        rng, jpegs, rows, rolls, truths, tries, at = np.random.default_rng([args.seed, args.part, len([*out.glob(f'{args.part}_*.npz')])]), [], [], [], [], [], 0
        for _ in range(2):
            wait(args.spare)
            b = bench.Bench(rng)
            for _ in range(TRIES):
                skill = "grip" if rng.random() < args.grips else "stand"
                if not b.begin(skill, rng):
                    continue
                shows, drive, every = [], Teach(b, rng), EVERY
                if policy and rng.random() < .85:
                    until, guide, every = rng.integers(20, 200), Teach(b), AGAIN  # then the teacher shows the way out of there
                    drive = lambda *a: (policy if a[0] < until else guide)(*a)
                ok = attempt(b, rng, drive, shows, bumps=.03 if rng.random() < .5 else 0, every=every)
                done[skill][0] += ok
                done[skill][1] += 1
                for ims, numbers, todo, truth in shows:
                    spans = []
                    for im in ims:
                        jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
                        jpegs.append(jpg)
                        spans += [at, len(jpg)]
                        at += len(jpg)
                    rows.append(numbers), rolls.append(todo), truths.append(truth), tries.append((n, ok, *spans))
                n += 1
            b.close()
        (out / f"{part}.jpgs").write_bytes(b"".join(jpegs))
        np.savez(out / f"{part}.tmp.npz", numbers=np.array(rows, np.float32), todo=np.array(rolls, np.float32), truth=np.array(truths, np.float32), tries=np.array(tries, np.int64))
        (out / f"{part}.tmp.npz").rename(out / f"{part}.npz")
        print(time.strftime("%H:%M:%S"), part, len(rows), "lessons,", ", ".join(f"{s} {a} of {b}" for s, (a, b) in done.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["make", "exam", "tally"])
    ap.add_argument("name", nargs="?", default="sim_touch")
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grips", type=float, default=.4, help="how many of the tries are grips")
    ap.add_argument("--gb", type=float, default=3, help="stop once the recordings take so much of the disk")
    ap.add_argument("--spare", type=float, default=5, help="GB of memory that have to stay free")
    ap.add_argument("--threads", type=int, default=0, help="have the policy think on so many of the processor's, not on the graphics card")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--tries", type=int, default=100, help="for each skill and case")
    ap.add_argument("--skills", default="grip,stand")
    ap.add_argument("--who", default="policy,hand")
    ap.add_argument("--films", type=int, default=2, help="sheets to keep of each kind")
    args = ap.parse_args()
    {"make": make, "exam": exam, "tally": lambda args: tally(args.policy)}[args.what](args)


if __name__ == "__main__":
    main()
