"""Teaches a small network what demo() recorded, from those recordings alone:   uv run --project vla vla/small.py play

Its eyes are the first three quarters of a ResNet-18, that has learned from a million photos. What they make of the two pictures goes to a
small transformer, with where the joints are and the words of the sentence, and that says the goals for the next two seconds. It is 9 million
numbers to SmolVLA's 450, and it only knows the things and the words in its recordings. But it learns in half an hour.
"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.ops import FrozenBatchNorm2d

import drive
from dataset import film
from demo import CAMERAS, state
from hands import Refused

HERE = Path(__file__).parent
SIZE = 320, 180  # of its pictures
EVERY = 2  # it starts from every second picture: the one between looks the same
CHUNK = 50  # goals, 25 a second
WIDE = 256  # numbers for each spot, word or goal


def split(ask):
    """Its words, each with its place: `the cap on the box` isn't `the box on the cap`."""
    return [f"{i} {word}" for i, word in enumerate(ask.lower().split())]


def layers(kind, n):
    return nn.ModuleList(kind(WIDE, 8, 4 * WIDE, .1, "gelu", batch_first=True, norm_first=True) for _ in range(n))


class Small(nn.Module):
    def __init__(self, words, scale, pretrained=False):
        """words: all that it will know. scale: [state or goal, mean or spread, 6 numbers]."""
        super().__init__()
        net = resnet18(weights="DEFAULT" if pretrained else None, norm_layer=FrozenBatchNorm2d)  # a few recordings would spoil its batch norms
        self.words, self.eyes = words, nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        self.spot, self.where = nn.Linear(256, WIDE), nn.Parameter(torch.randn(1, len(CAMERAS) * 12 * 20, WIDE) * .02)
        self.word, self.joints = nn.Embedding(len(words) + 1, WIDE, padding_idx=0), nn.Linear(6, WIDE)
        self.think, self.thought = layers(nn.TransformerEncoderLayer, 2), nn.LayerNorm(WIDE)
        self.when, self.act = nn.Parameter(torch.randn(1, CHUNK, WIDE) * .02), layers(nn.TransformerDecoderLayer, 4)
        self.say = nn.Sequential(nn.LayerNorm(WIDE), nn.Linear(WIDE, 6))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("photos", torch.tensor([[.485, .456, .406], [.229, .224, .225]]).view(2, 3, 1, 1))  # what it is used to

    def spell(self, asks):
        """Sentences as numbers, one for each word. All as long as the longest that it knows, or a short one would look different when it drives."""
        rows = [[self.words.index(w) + 1 for w in split(ask)] for ask in asks]
        return torch.tensor([r + [0] * (max(int(w.split()[0]) for w in self.words) + 1 - len(r)) for r in rows])

    def forward(self, pictures, state, words):
        """pictures: [n, cameras, 3, high, wide], from 0 to 1. Returns the goals, in units of `scale`."""
        x = self.eyes((pictures.flatten(0, 1) - self.photos[0]) / self.photos[1])
        x = self.spot(x.flatten(2).transpose(1, 2)).reshape(len(pictures), -1, WIDE) + self.where
        for layer in self.think:
            x = layer(x)
        known = torch.cat([self.thought(x), self.joints((state - self.scale[0, 0]) / self.scale[0, 1])[:, None], self.word(words)], 1)
        x = self.when.expand(len(pictures), -1, -1)
        for layer in self.act:
            x = layer(x, known)
        return self.say(x)


def shrink(im):
    return cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)


class Policy(drive.Policy):
    steps = CHUNK  # all that it says, before it looks again. With half of that it hesitated over the thing: 3 of 10 simulated desks, not 8

    def __init__(self, folder, hands, now):
        self.on = "cuda" if torch.cuda.is_available() else "cpu"
        saved = torch.load(folder / "small.pt", map_location=self.on, weights_only=True)
        self.net = Small(saved["words"], saved["net"]["scale"]).to(self.on).eval()
        self.net.load_state_dict(saved["net"])
        self.knows, self.hands, self.now = " and ".join(f'"{ask}"' for ask in saved["asks"]), hands, now

    def plan(self, ask):
        if {*split(ask)} - {*self.net.words}:
            raise Refused(f"policy: it only knows {self.knows}")
        pictures = torch.tensor(np.stack([shrink(im)[..., ::-1] for im in self.now()]).copy(), device=self.on).permute(0, 3, 1, 2)[None] / 255
        with torch.inference_mode():
            goals = self.net(pictures, torch.tensor(state(self.hands), dtype=torch.float32, device=self.on)[None], self.net.spell([ask]).to(self.on))[0]
            return (goals * self.net.scale[1, 1] + self.net.scale[1, 0]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", nargs="+", help="folders in recordings/")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    out = HERE / "runs" / ("small_" + args.name[0].replace("/", "_"))
    if (out / "small.pt").exists():
        raise SystemExit(f"{out} is there already: move it, or delete it")
    out.mkdir(parents=True, exist_ok=True)

    demos = [one for name in args.name for one in sorted((HERE / "recordings" / name).iterdir()) if (one / "ask.json").exists()]
    asks = [json.loads((one / "ask.json").read_text()) for one in demos]
    rows = [np.load(one / "arm.npy").astype(np.float32) for one in demos]
    pictures, states, goals, which = [], [], [], []
    for one, row in zip(demos, rows):
        starts = np.arange(0, len(row), EVERY)
        pictures += zip(*[[cv2.imencode(".jpg", shrink(im))[1] for im in list(film(one / f"{c}.mp4"))[::EVERY]] for c in CAMERAS], strict=True)
        states.append(row[starts, 0])
        goals.append(row[np.minimum(starts[:, None] + np.arange(CHUNK), len(row) - 1), 1])  # after the end: stay there
        which += [len(states) - 1] * len(starts)
        print(f"\rLooking at recording {len(states)} of {len(demos)}", end="", flush=True)

    every = np.concatenate(rows)
    net = Small(sorted({w for ask in asks for w in split(ask)}), np.stack([every.mean(0), every.std(0) + .01], 1), True).cuda()
    words, which = net.spell(asks).cuda(), torch.tensor(which).cuda()
    states, goals = [torch.tensor(np.concatenate(x)).cuda() for x in (states, goals)]
    goals = (goals - net.scale[1, 0]) / net.scale[1, 1]
    groups = [dict(params=[p for q, p in net.named_parameters() if q.startswith("eyes") == eyes], lr=lr) for eyes, lr in ((True, 4e-5), (False, 2e-4))]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2, fused=True)
    rate = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / 500, .02 + .98 * (1 + math.cos(math.pi * i / args.steps)) / 2))
    print(f"\n{len(pictures)} pictures of each camera, {sum(p.numel() for p in net.parameters()) / 1e6:.0f} million numbers to learn", flush=True)
    net.train()
    t0, losses, pool = time.time(), [], ThreadPoolExecutor(4)
    for step in range(1, args.steps + 1):
        i = torch.randint(len(pictures), (args.batch,))
        x = np.stack(list(pool.map(lambda jpg: cv2.imdecode(jpg, cv2.IMREAD_COLOR), [jpg for k in i for jpg in pictures[k]])))
        x = torch.from_numpy(x).cuda().unflatten(0, (args.batch, -1)).permute(0, 1, 4, 2, 3) / 255
        light, tint = torch.rand(2, args.batch, len(CAMERAS), 3, 1, 1, device="cuda") - .5
        x = ((x - .5) * (1 + .3 * light[:, :, :1]) + .5 + .2 * tint).clamp(0, 1)  # as if the light were another one
        i = i.cuda()
        with torch.autocast("cuda", torch.bfloat16):
            loss = (net(x, states[i], words[which[i]]) - goals[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step(), rate.step()
        losses.append(loss.detach())
        if step % 200 == 0:
            each = (time.time() - t0) / step
            print(f"step {step}, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB, off by {torch.stack(losses[-200:]).mean():.4f}, {each:.2f} s a step, {each * (args.steps - step) / 60:.0f} minutes to go", flush=True)
        if step % 2000 == 0 or step == args.steps:
            torch.save(dict(net=net.state_dict(), words=net.words, asks=sorted(a for a in set(asks) if asks.count(a) > 4)), out / "small.pt")


if __name__ == "__main__":
    main()
