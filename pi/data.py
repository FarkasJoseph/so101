"""What the model learns from. Three kinds of data, drawn fresh for every batch:

    robot   the arm doing a to-do list: pictures, joint angles, the instruction, the step it is on, and the actions
    hand    a cartoon hand doing the same kind of thing: pictures, the instruction and the step, but no actions
    web     a picture with a question and its answer, in place of the internet data pi1 learned from

Episodes are recorded once, as joint angles and object poses (`uv run data.py`, 8 minutes, 250 MB). Colours are only
painted on when a sample is drawn, so one episode is hundreds of different ones for the robot, and thousands for the hand.

Some things are held back from the robot, to see what it can pick up from the other two: it never sees a purple or orange
cube or pad, and is never asked for the pairs in HELD_PAIRS. The hand and the web questions have all of them.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import world as W

FILE = W.ROOT / "data" / "episodes.npz"
CHUNK = 16  # actions predicted at a time: 1.6 s
KNOWN = 4  # the first four colours are the robot's, the last two it never sees
HELD_PAIRS = {(c, (c + 1) % KNOWN) for c in range(KNOWN)}  # red on green, green on blue, blue on yellow, yellow on red
XBINS, YBINS = 32, 24  # "where is" is answered on a grid over the front picture
WORDS = ["<pad>", "<end>", "put", "then", "cube", "pad", "on", "where", "what", "is", "hand", "holding", "list", "nothing",
         *W.NAMES, *[f"x{i}" for i in range(XBINS)], *[f"y{i}" for i in range(YBINS)]]
ID = {w: i for i, w in enumerate(WORDS)}
ASK, ANSWER, STEP = 20, 14, 6  # words of instruction or question, of answer, of the step being done


# --- recording ---

def record(job):
    """Episodes from one process: lists of up to three placements, half of them with the arm shoved now and then, so that
    the data shows how to recover. `pushed` marks the actions during a shove."""
    seed, n = job
    rng, env, out = np.random.default_rng(seed), W.Env(W.make_model()), []
    while len(out) < n:
        k = rng.choice([1, 2, 3], p=[.4, .3, .3])
        todo = np.stack([rng.permutation(W.NCUBE)[:k], rng.permutation(W.NPAD)[:k]], 1)
        env.reset(rng)
        expert, rough, push, left, extra = W.Expert(env, todo, rng.uniform(.17, .23)), rng.random() < .5, np.zeros(6), 0, 0
        Q, A, S, P = [], [], [], []
        for _ in range(90 * k):
            now = expert.current()
            extra += now == k
            if extra > 14:  # home, and a moment of staying there
                break
            if rough and not left and rng.random() < .05:
                push, left = rng.normal(0, .05, 6), rng.integers(2, 7)
            Q.append(env.d.qpos.copy())
            A.append(expert.act())
            S.append(now)
            P.append(left > 0)
            env.step(A[-1] + push * (left > 0))
            left = max(0, left - 1)
        if extra > 14:
            out.append((np.array(Q, np.float32), np.array(A, np.float32), np.array(S, np.int8), np.array(P),
                        env.d.mocap_pos[:, :2].astype(np.float32), np.pad(todo, ((0, 3 - k), (0, 0)), constant_values=-1)))
    return out


def record_all(n, workers):
    t = time.time()
    with ProcessPoolExecutor(workers) as pool:
        eps = []
        for part in pool.map(record, [(s, 50) for s in range(n // 50)]):
            eps += part
            if len(eps) % 1000 == 0:
                print(f"{len(eps)} episodes, {time.time() - t:.0f} s", flush=True)
    import render
    q = np.concatenate([e[0] for e in eps])
    ends = np.cumsum([len(e[0]) for e in eps])
    FILE.parent.mkdir(exist_ok=True)
    np.savez(FILE, q=q, tip=render.tips(q, W.Env(W.make_model())), a=np.concatenate([e[1] for e in eps]),
             stage=np.concatenate([e[2] for e in eps]), pushed=np.concatenate([e[3] for e in eps]),
             start=np.r_[0, ends[:-1]], end=ends, pads=np.array([e[4] for e in eps]), todo=np.array([e[5] for e in eps]))
    print(f"{len(eps)} episodes, {len(q)} actions, {time.time() - t:.0f} s -> {FILE}")


# --- batches ---

def say(text, length):
    ids = [ID[w] for w in text.split()]
    return ids + [0] * (length - len(ids))


def words(ids):
    return " ".join(WORDS[i] for i in ids.tolist() if i > 1)


def steps(todo, cubes, pads):
    """Each placement in words, and what is left to do after the last one."""
    return [f"{W.NAMES[cubes[i]]} cube on {W.NAMES[pads[j]]} pad" for i, j in todo if i >= 0] + ["nothing"]


def instruction(todo, cubes, pads):
    """put red cube on blue pad then green cube on yellow pad"""
    return "put " + " then ".join(steps(todo, cubes, pads)[:-1])


def paint(rng, todo, robot):
    """Colours for the cubes and pads. The robot's data leaves out the held-back colours and pairs."""
    while True:
        cubes, pads = (rng.permutation(KNOWN if robot else len(W.NAMES))[:3] for _ in range(2))
        if not robot or not any((cubes[i], pads[j]) in HELD_PAIRS for i, j in todo if i >= 0):
            return cubes, pads


class Batches:
    """Endless batches with n = {"robot": .., "hand": .., "web": ..} samples, drawn on the GPU as they are asked for. The
    robot's come from the first `robot` episodes only: robot time is what costs, hands and questions are everywhere. With
    lessons (practice.py's), half of the robot's come from those. varied: every picture in another room, through cameras that
    are up to a few cm off, with joints whose zeros are about a degree off."""

    def __init__(self, n, seed=0, future=True, robot=None, jitter=.5, file=FILE, lessons=(), varied=False):
        import render
        self.n, self.rng, self.future, self.jitter, self.varied = n, np.random.default_rng(seed), future, 2 if varied else jitter, varied
        z = np.load(file)
        self.z = {k: z[k] for k in z.files}
        self.stats, self.recorded, self.first = action_stats(self.z), len(z["q"]), len(z["start"])  # lessons come after
        for new in lessons:
            shift = {"start": len(self.z["q"]), "end": len(self.z["q"])}
            self.z = {k: np.concatenate([v, new[k] + shift[k] if k in shift else new[k]]) for k, v in self.z.items()}
        self.q, self.tip = torch.tensor(self.z["q"]).cuda(), torch.tensor(self.z["tip"]).cuda()
        self.a = torch.tensor(self.z["a"]).cuda()
        self.episode = np.repeat(np.arange(len(self.z["start"])), self.z["end"] - self.z["start"])
        self.robot = self.z["end"][robot - 1] if robot else self.recorded  # how many of the moments the robot gets
        self.see = {}
        if n.get("robot"):
            self.see["robot"] = render.Renderer(n["robot"], varied=varied)
        if n.get("hand", 0) + n.get("web", 0):
            self.see["hand"] = render.Renderer(n.get("hand", 0) + n.get("web", 0), hand=True, varied=varied)

    def pick(self, n, robot):
        """n moments, each with its own colours: (step, episode, cube colours, pad colours)."""
        t = self.rng.integers(self.robot if robot else self.recorded, size=n)
        if robot and len(self.z["start"]) > self.first:
            e = self.rng.integers(self.first, len(self.z["start"]), size=n // 2)
            t[:n // 2] = self.z["start"][e] + self.rng.integers(self.z["end"][e] - self.z["start"][e] - CHUNK + 1)
        e = self.episode[t]
        colors = [paint(self.rng, self.z["todo"][k], robot) for k in e]
        return t, e, np.array([c for c, _ in colors]), np.array([p for _, p in colors])

    def __next__(self):
        out, z = {}, self.z
        for kind, see in self.see.items():
            n = see.n
            t, e, cubes, pads = self.pick(n, kind == "robot")
            args = [torch.tensor(x).cuda() for x in (z["pads"][e], cubes, pads)]
            ti = torch.tensor(t).cuda()
            if self.varied:
                see.vary(self.rng)
            camera = see.nudge(self.rng, self.jitter)
            pics = [p.clone() for p in see(self.q[ti], *args, tip=self.tip[ti], camera=camera)]
            b = {"front": pics[0]}
            if self.future:  # the same table through the same camera, CHUNK actions later
                soon = torch.tensor(np.minimum(t + CHUNK, z["end"][e] - 1)).cuda()
                b["future"] = see(self.q[soon], *args, tip=self.tip[soon])[0].clone()
            text = [instruction(z["todo"][k], c, p) for k, c, p in zip(e, cubes, pads)]
            step = [steps(z["todo"][k], c, p)[z["stage"][i]] + " <end>" for i, k, c, p in zip(t, e, cubes, pads)]
            if kind == "robot":
                b |= {"wrist": pics[1], "ask": text, "step": step}
                b["state"], b["action"], b["mask"] = self.actions(t, e)
                if self.varied:
                    b["state"] = b["state"] + torch.tensor(np.radians(self.rng.normal(0, 1, (n, 6)) * [1, 1, 1, 1, 1, 0]), dtype=torch.float32).cuda()
                out["robot"] = b
            else:
                m = self.n.get("hand", 0)
                if m:
                    out["hand"] = {k: v[:m] for k, v in b.items()} | {"ask": text[:m], "step": step[:m]}
                if m < n:
                    things = np.concatenate([z["q"][t][:, 6:].reshape(n, 3, 7)[..., :3], np.pad(z["pads"][e], ((0, 0), (0, 0), (0, 1)))], 1)
                    where = see.pixel(camera, things)
                    qa = [self.question(t[i], things[i], where[i], cubes[i], pads[i]) for i in range(m, n)]
                    out["web"] = {"front": b["front"][m:], "ask": [q for q, _ in qa], "answer": [a for _, a in qa]}
            for part in out.values():
                for k, length in (("ask", ASK), ("answer", ANSWER), ("step", STEP)):
                    if isinstance(part.get(k), list):
                        part[k] = torch.tensor([say(s, length) for s in part[k]]).cuda()
        return out

    def actions(self, t, e):
        """The next CHUNK actions, as moves from where the arm is now (the gripper's as they are), scaled to about 1. Past
        the episode's end the last one holds. The mask drops what follows a shove: nobody could have known."""
        z = self.z
        inside = np.minimum(t[:, None] + np.arange(CHUNK), z["end"][e][:, None] - 1)
        shoved = np.cumsum(z["pushed"][inside], 1) - z["pushed"][inside] > 0  # some earlier action of the chunk was
        q, a = self.q[torch.tensor(t).cuda()][:, :6], self.a[torch.tensor(inside).cuda()]
        return q, encode(a, q, self.stats), torch.tensor(~shoved).cuda()

    def question(self, t, things, where, cubes, pads):
        """One of a few kinds of question about a picture, and its answer. things: the cubes' and pads' places on the
        table (m), where: in the picture."""
        names = [f"{W.NAMES[c]} cube" for c in cubes] + [f"{W.NAMES[p]} pad" for p in pads]
        kind, k = self.rng.choice(["where", "on", "holding", "list"], p=[.5, .15, .15, .2]), self.rng.integers(6)
        if kind == "where":
            x, y = np.clip(where[k] * [XBINS, YBINS], 0, [XBINS - 1, YBINS - 1]).astype(int)
            return f"where is {names[k]}", f"x{x} y{y} <end>"
        if kind == "list":  # everything on the table, left to right
            return "list", " ".join(names[i] for i in np.argsort(where[:, 0])) + " <end>"
        if kind == "on":
            pad = 3 + k % 3
            found = [names[i] for i in range(3) if np.abs(things[i] - things[pad])[:2].max() < W.PAD and things[i, 2] < .02]
            return f"what is on {names[pad]}", " ".join(found[:1] or ["nothing"]) + " <end>"
        found = [names[i] for i in range(3) if things[i, 2] > .02 and np.linalg.norm(things[i] - self.z["tip"][t][:3]) < .02]
        return "what is hand holding", " ".join(found[:1] or ["nothing"]) + " <end>"


# --- actions as the model sees them ---

def action_stats(z):
    """Scale of each joint's move for each action of a chunk, and the gripper's middle and scale. The first actions are small
    moves, and they are the ones that get carried out."""
    t = np.random.default_rng(0).integers(len(z["a"]) - CHUNK, size=20000)
    d = z["a"][t[:, None] + np.arange(CHUNK), :5] - z["q"][t, None, :5]
    size = np.percentile(np.abs(d), 95, axis=0)
    return {"scale": torch.tensor(np.c_[size, np.full(CHUNK, .36)], dtype=torch.float32).cuda(), "mid": torch.tensor([0, 0, 0, 0, 0, .19]).cuda()}


def encode(a, q, stats):
    base = torch.cat([q[:, :5], 0 * q[:, :1]], 1)[:, None]
    return (a - base - stats["mid"]) / stats["scale"]


def decode(x, q, stats):
    base = torch.cat([q[:, :5], 0 * q[:, :1]], 1)[:, None]
    return x * stats["scale"] + stats["mid"] + base


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Records the expert's episodes into data/episodes.npz.")
    ap.add_argument("-n", type=int, default=20000, help="episodes")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    record_all(args.n, args.workers)
