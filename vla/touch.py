"""Learns the seconds of contact from lessons.py's recordings:   uv run --project vla vla/touch.py sim_touch

It is small.py's network for another job: small.py says where the joints go in the next two seconds, this one how the hand moves in the next half second, seen from
the hand itself: mm across the jaws, along the block and up, deg of pitch and roll, and what the jaws are told. It looks again five times a second. Driver turns what it
says into goals for the joints.
"""
import argparse
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torchvision.models import resnet18
from torchvision.ops import FrozenBatchNorm2d

import bench
import demo
import lessons
from arm import ARM, read_arm
from hands import Bumped, Refused
from policy import follow
from skills import HZ
from teacher import ROOM, TICK, goal

HERE = Path(__file__).parent
CHUNK, WIDE, SEES = 15, 256, 2  # goals, 25 a second. Numbers for each spot or goal. Cameras
UNITS = torch.tensor([10, 10, 10, 3, 4, 20.])  # what counts as much as what: mm, mm, mm, deg, deg, mm of the jaws
SEEN, WORTH = torch.tensor([3, 3, 5, 5, 5, 5.]), 1  # the same for how the block is in the hand, which it learns to say too (Scene.truth()), and how much that counts beside the goals
FASTEST = 100  # deg/s
STRAYS = 110, 40  # mm and deg from where it began: neither skill takes the hand any further, so something is wrong
TILTS = 16  # deg: no block needs the hand to turn any more than this to stand upright. When everything looked unlike its lessons it went on and on
STANDS = 23  # which of lessons.feel()'s numbers says that it is to stand a block up


def layers(kind, n):
    return nn.ModuleList(kind(WIDE, 8, 3 * WIDE, .05, "gelu", batch_first=True, norm_first=True) for _ in range(n))


class Touch(nn.Module):
    def __init__(self, scale, pretrained=False):
        """scale: [mean or spread, the numbers of lessons.feel()]."""
        super().__init__()
        net = resnet18(weights="DEFAULT" if pretrained else None, norm_layer=FrozenBatchNorm2d)
        self.edges = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1).requires_grad_(False)  # these are fine as they are, and it learns half as fast again without them
        self.eyes = nn.Sequential(net.layer2, net.layer3)
        self.spot, self.where = nn.Linear(256, WIDE), nn.Parameter(torch.randn(1, SEES * 12 * 20, WIDE) * .02)
        self.feel = nn.Sequential(nn.Linear(len(scale[0]), WIDE), nn.GELU(), nn.Linear(WIDE, 2 * WIDE))
        self.think, self.thought = layers(nn.TransformerEncoderLayer, 2), nn.LayerNorm(WIDE)
        self.when, self.act = nn.Parameter(torch.randn(1, CHUNK, WIDE) * .02), layers(nn.TransformerDecoderLayer, 3)
        self.say, self.see = nn.Sequential(nn.LayerNorm(WIDE), nn.Linear(WIDE, 6)), nn.Linear(WIDE, len(SEEN))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("photos", torch.tensor([[.485, .456, .406], [.229, .224, .225]]).view(2, 3, 1, 1))

    def forward(self, pictures, numbers):
        """pictures: [n, cameras, 3, high, wide], from 0 to 1. Returns the goals, [n, CHUNK, 6] in UNITS, and how the block is in the hand, in SEEN."""
        with torch.no_grad():
            x = self.edges(((pictures.flatten(0, 1) - self.photos[0]) / self.photos[1]).contiguous(memory_format=torch.channels_last))
        x = self.eyes(x)
        x = self.spot(x.flatten(2).transpose(1, 2)).reshape(len(pictures), -1, WIDE) + self.where
        felt = self.feel((numbers - self.scale[0]) / self.scale[1]).unflatten(1, (2, WIDE))
        x = torch.cat([felt, x], 1)
        for layer in self.think:
            x = layer(x)
        known, x = self.thought(x), self.when.expand(len(pictures), -1, -1)
        for layer in self.act:
            x = layer(x, known)
        return self.say(x), self.see(known[:, 0])


class Driver:
    """The policy at the wheel, on the desk or on bench.py's: call it as lessons.attempt() does."""

    def __init__(self, folder, threads=0):
        """threads: on so many of the processor's. 0: on the graphics card, if there is one."""
        self.on = "cuda" if not threads and torch.cuda.is_available() else "cpu"
        if self.on == "cpu":
            torch.set_num_threads(threads or 4)
        self.queue = torch.cuda.Stream(priority=-1) if self.on == "cuda" else None  # in the common one it waits up to half a second behind SAM 3
        saved = torch.load(Path(folder) / "touch.pt", map_location=self.on, weights_only=True)
        self.net = Touch(saved["scale"]).to(self.on).eval()
        self.net.load_state_dict(saved["net"])

    def __call__(self, t, scene, pictures, numbers):
        with torch.inference_mode(), torch.cuda.stream(self.queue):
            x = torch.from_numpy(np.stack(pictures)[..., ::-1].copy()).to(self.on).permute(0, 3, 1, 2)[None] / 255
            goals, seen = self.net(x, torch.from_numpy(numbers).to(self.on)[None])
            self.truth, rows = (seen[0].cpu() * SEEN).numpy(), (goals[0].cpu() * UNITS).numpy()  # how the block is in the hand, as it sees it
        if numbers[STANDS] and rows[lessons.AGAIN - 1, 5] > bench.SHUTS and numbers[5] < numbers[STANDS + 3] + ROOM - 3:
            rows[:, 1:3] = 0  # until the jaws are open it only goes to the side: going back with a finger still at the block pulls it over
        return rows


class Policy(Driver):
    """For ../agent/server.py --policy, when that is a folder with a touch.pt. It has only ever driven the simulated arm."""
    fingers, turned = False, (0, 0, 0)  # turned: how the arm has been on the desk since this has learnt, see agent/grain.py
    sizes, out = dict(long=(43, 62), wide=(19, 28), high=(7, 14)), dict(grip=(165, 300))  # mm: the blocks that it has learnt with, and how far from the base. Not "stand" yet:
    # it has learnt that on an arm with less play than the real one, so it leant on what it set down, and 2 of 10 fell as the arm sprang down
    knows = """"grip", with the open hand 3 to 8 cm over a flat block, "grip by the end", so that it can be stood up afterwards, and "stand", with
                         one upright in the level hand, up to 6 cm over the place where it is to stand"""

    def __init__(self, folder, hands, now, net=None):
        """now(): the newest pictures of the wrist's camera and of the one at the side (BGR). net: what it has learnt, if that is loaded already."""
        if net is None:
            super().__init__(folder)
        else:
            self.net, self.on, self.queue = net, next(net.parameters()).device, None
        self.hands, self.now = hands, now

    def pictures(self):
        (wrist, side), tip = self.now(), self.hands.kin.fk(read_arm(self.hands.bus))[0]
        tip = Rotation.from_euler("z", self.turned[0], degrees=True).apply(tip) + [*self.turned[1:], 0]  # where that would have been before: the camera at the side stayed where it was
        return bench.cut(wrist, *bench.CUT), bench.cut(side, *bench.window(tip), bench.AROUND[0])

    def do(self, ask, say=print, about=(48, 25.5, 8.5)):
        """A skill for Hands. about: how big the block is (mm)."""
        hands, kin = self.hands, self.hands.kin
        ask, end, _ = ask.partition(" by the end")
        if ask not in lessons.MOST:
            raise Refused(f"policy: it only knows {self.knows}")
        along = max(0, bench.HOLD - about[0] / 2) if end else 0  # mm beyond its middle, towards the wrist's camera
        if (ask == "stand") != bool(hands.holding()):
            raise Refused("policy: it has to hold the block already" if ask == "stand" else "it is holding something: put that down first")
        past, first, left, rests, began = deque([demo.goal(hands)] * 4, maxlen=4), None, None, 0, bench.pitch(kin, demo.state(hands))
        sent = deque([past[-1][:5]], maxlen=HZ // 5)
        for k in range(lessons.MOST[ask] // lessons.AGAIN):
            now = demo.state(hands)
            tip = kin.fk(now[:5])[0].copy()
            if lessons.over(ask, now, past[-1], tip, left):
                break
            if ask == "grip" and k > 12 and not hands.grip.closed:  # of 104 good grips on the real arm all had begun to close by then
                say("policy: it hesitates")
                break
            first = tip if first is None else first
            if np.linalg.norm(tip - first) > STRAYS[0] or abs(bench.pitch(kin, now) - began) > STRAYS[1]:
                yield dict(zip(ARM, now[:5]))
                if ask != "stand":  # the open hand has touched nothing, so that is only a miss
                    raise Refused("policy: the hand went astray and found nothing")
                raise Bumped("policy: the hand went astray, so the arm holds there")
            rows = self(0, None, self.pictures(), lessons.feel(kin, now, past[-1], past[0], ask, along, about))
            rests = rests + 1 if lessons.keeps(ask, rows) else 0
            if rests > 3 or ask == "stand" and left is None and abs(bench.pitch(kin, now) - began) > TILTS:
                leans = f"its top leans {abs(self.truth[0]):.0f} deg {'away from' if self.truth[0] > 0 else 'towards'} the arm"
                say(f"policy: it can't bring it upright here, so it keeps it: {leans}" if now[5] > about[1] - 8 else "policy: there is nothing in the jaws any more")
                break
            goals = [goal(kin, row, past[-1]) for row in rows[:lessons.AGAIN]]
            left = tip if left is None and goals[-1][5] > bench.SHUTS else left
            yield from follow(hands, goals, TICK, bench.SHUTS, FASTEST, sent)
            past.extend(np.r_[g[:5], bench.SHUT if g[5] < bench.SHUTS else g[5]] for g in goals)
        else:
            say(f"policy: it hadn't finished after {lessons.MOST[ask] * TICK:.0f} s")
        hands.extra = np.zeros(5)


class Lessons:
    """All parts of some recordings, or with NAME:stand only the lessons for that skill: both of these have those count double. The pictures stay on the disk, and new
    parts can come in while it learns."""

    def __init__(self, folders):
        self.folders, self.parts, self.size = folders, {}, 0
        self.fresh()

    def fresh(self):
        for folder, _, only in [f.partition(":") for f in self.folders]:
            for f in sorted((HERE / "recordings" / folder).glob("*.npz")):
                if (f, only) in self.parts or f.name.endswith(".tmp.npz"):
                    continue
                with np.load(f) as z:
                    some = z["numbers"][:, STANDS] == (only == "stand") if only else slice(None)
                    truth = z["truth"] if "truth" in z else np.full((len(z["todo"]), len(SEEN)), np.nan, np.float32)
                    self.parts[f, only] = z["numbers"][some], z["todo"][some], truth[some], z["tries"][some], np.memmap(str(f)[:-4] + ".jpgs", np.uint8, "r")
        self.numbers, self.todo, self.truth, self.tries = [np.concatenate([p[k] for p in self.parts.values()]) for k in range(4)]
        self.of = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(self.parts.values())])
        self.jpgs, self.size = [p[4] for p in self.parts.values()], len(self.numbers)

    def pictures(self, i):
        _, _, *spans = self.tries[i]
        return np.stack([cv2.imdecode(np.asarray(self.jpgs[self.of[i]][at:at + n]), cv2.IMREAD_COLOR) for at, n in zip(spans[::2], spans[1::2])])


def another_light(x):
    """Pictures as if the light, the camera's own colours and its sharpness were others, and with something in front of a part of them now and then."""
    n, on = x.shape[:2], x.device
    some = lambda *size: torch.rand(*size, device=on, dtype=x.dtype)
    x = x * (.7 + .6 * some(*n, 1, 1, 1)) * (.88 + .24 * some(*n, 3, 1, 1)) + .16 * (some(*n, 3, 1, 1) - .5)
    middle = x.mean((-1, -2), keepdim=True)
    x = middle + (x - middle) * (.7 + .6 * some(*n, 1, 1, 1))
    grey = x.mean(2, keepdim=True)
    x = grey + (x - grey) * (.4 + 1.1 * some(*n, 1, 1, 1))
    x = x.clamp(1e-3, 1) ** (.7 + .7 * some(*n, 1, 1, 1))
    soft = lambda x: torch.nn.functional.avg_pool2d(x.flatten(0, 1), 3, 1, 1).view_as(x)
    x = torch.lerp(x, soft(x), 1.6 * some(*n, 1, 1, 1) - .4)  # below 0 it is sharper
    x = torch.lerp(x, soft(soft(x)), (2 * some(*n, 1, 1, 1) - 1).clamp(0))  # and the camera at the side is out of focus
    x = x + (torch.rand_like(x) - .5) * .12 * some(*n, 1, 1, 1)
    high, wide = x.shape[-2:]
    rows, columns = torch.arange(high, device=on).view(1, 1, -1, 1), torch.arange(wide, device=on).view(1, 1, 1, -1)
    y0, x0, h, w = some(*n, 1, 1) * high, some(*n, 1, 1) * wide, some(*n, 1, 1) * 40, some(*n, 1, 1) * 60
    hide = (rows > y0) & (rows < y0 + h) & (columns > x0) & (columns < x0 + w) & (some(*n, 1, 1) < .25)
    x = torch.where(hide[:, :, None], some(*n, 3, 1, 1), x)
    gone = some(n[0], 1, 1, 1) < .06  # a camera that shows nothing: then the other one has to do
    x[:, 1] = torch.where(gone, torch.zeros_like(x[:, 1]), x[:, 1])
    return x.clamp(0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", nargs="+", help="folders in recordings/")
    ap.add_argument("--out", help="a folder in runs/. By itself it is the first name")
    ap.add_argument("--go-on", type=Path, help="start from what this one has learnt")
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--rate", type=float, default=3e-4)
    args = ap.parse_args()
    out = HERE / "runs" / (args.out or args.name[0].partition(":")[0])
    out.mkdir(parents=True, exist_ok=True)
    taught = Lessons(args.name)
    saved = torch.load(args.go_on / "touch.pt", map_location="cpu", weights_only=True) if args.go_on else None
    scale = saved["scale"] if saved else torch.from_numpy(np.stack([taught.numbers.mean(0), taught.numbers.std(0) + .05]))
    net = Touch(scale, not saved).cuda().to(memory_format=torch.channels_last)
    if saved:
        net.load_state_dict(saved["net"], strict=False)
    groups = [dict(params=[p for q, p in net.named_parameters() if q.startswith("eyes") == eyes and p.requires_grad], lr=args.rate * (.3 if eyes else 1)) for eyes in (True, False)]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2, fused=True)
    first, units, pool = [g["lr"] for g in groups], UNITS.cuda(), ThreadPoolExecutor(5)
    print(f"{taught.size} lessons, {sum(p.numel() for p in net.parameters()) / 1e6:.0f} million numbers to learn", flush=True)

    def batch(i):
        return np.stack([taught.pictures(k) for k in i]), taught.numbers[i], taught.todo[i], taught.truth[i]

    def draw():
        return [pool.submit(batch, np.random.randint(0, taught.size, args.batch // 4)) for _ in range(4)]
    net.train()
    t0, step, losses, ready = time.time(), 0, [], [draw() for _ in range(3)]
    while (share := (time.time() - t0) / 60 / args.minutes) < 1:
        step += 1
        for g, lr in zip(opt.param_groups, first):
            g["lr"] = lr * min(step / 300, .02 + .98 * (1 + math.cos(math.pi * share)) / 2)
        parts = [f.result() for f in ready.pop(0)]
        ready.append(draw())
        x, numbers, todo, truth = [torch.from_numpy(np.concatenate(p)).pin_memory().cuda(non_blocking=True) for p in zip(*parts)]
        x = another_light(x.flip(-1).permute(0, 1, 4, 2, 3).half() / 255)
        numbers = numbers + torch.randn_like(numbers) * scale[1].cuda() * .02
        with torch.autocast("cuda", torch.bfloat16):
            said, seen = net(x, numbers)
        known = truth.isfinite()  # the oldest lessons don't have it
        off, blind = (said.float() - todo / units).abs(), (seen.float() - truth.nan_to_num() / SEEN.cuda()).abs() * known
        loss = off.mean() + WORTH * blind.sum() / known.sum().clamp(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        losses.append(torch.cat([off.detach().mean((0, 1)), blind.detach().sum(0) / known.sum(0)]))
        if step % 200 == 0:
            each = torch.stack(losses[-200:]).nanmean(0).cpu()
            print(f"{time.strftime('%H:%M:%S')} step {step}, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB, off by {each[:6].mean():.4f}: " + " ".join(f"{e:.2f}" for e in each[:6] * UNITS)
                  + " (mm, mm, mm, deg, deg, mm), the block by " + " ".join(f"{e:.1f}" for e in each[6:] * SEEN) + f" (deg, deg, mm, ...), {(time.time() - t0) / step * 1000:.0f} ms a step, {taught.size} lessons, {args.minutes * (1 - share):.0f} minutes to go", flush=True)
        if step % 500 == 0:
            taught.fresh()
            keep(net, out, args)
    keep(net, out, args)


def keep(net, out, args):
    torch.save(dict(net=net.state_dict(), scale=net.scale.cpu()), out / "touch.tmp")
    (out / "from.json").write_text(json.dumps(vars(args) | dict(go_on=str(args.go_on)), default=str))
    for _ in range(60):
        try:
            return (out / "touch.tmp").replace(out / "touch.pt")
        except PermissionError:  # somebody is just reading the old one
            time.sleep(1)


if __name__ == "__main__":
    main()
