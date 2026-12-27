"""Learns the seconds of contact from lessons.py's recordings:   uv run --project vla vla/touch.py sim_touch

It is small.py's network for another job: small.py says where the joints go in the next two seconds, this one how the hand moves in the next half second, seen from
the hand itself: mm across the jaws, along the block and up, deg of pitch and roll, and what the jaws are told. It looks again five times a second. Driver turns what it
says into goals for the joints.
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

HERE = Path(__file__).parent
CHUNK, WIDE, SEES = 15, 256, 2  # goals, 25 a second. Numbers for each spot or goal. Cameras
UNITS = torch.tensor([10, 10, 10, 3, 4, 20.])  # what counts as much as what: mm, mm, mm, deg, deg, mm of the jaws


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
        self.say = nn.Sequential(nn.LayerNorm(WIDE), nn.Linear(WIDE, 6))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("photos", torch.tensor([[.485, .456, .406], [.229, .224, .225]]).view(2, 3, 1, 1))

    def forward(self, pictures, numbers):
        """pictures: [n, cameras, 3, high, wide], from 0 to 1. Returns [n, CHUNK, 6], in UNITS."""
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
        return self.say(x)


class Driver:
    """The policy at the wheel, on the desk or on bench.py's: call it as lessons.attempt() does."""

    def __init__(self, folder, threads=0):
        """threads: on so many of the processor's, for when the graphics card is busy. 0: on the card."""
        self.on = "cpu" if threads else "cuda"
        if threads:
            torch.set_num_threads(threads)
        saved = torch.load(Path(folder) / "touch.pt", map_location=self.on, weights_only=True)
        self.net = Touch(saved["scale"]).to(self.on).eval()
        self.net.load_state_dict(saved["net"])

    def __call__(self, t, scene, pictures, numbers):
        x = torch.from_numpy(np.stack(pictures)[..., ::-1].copy()).to(self.on).permute(0, 3, 1, 2)[None] / 255
        with torch.inference_mode():
            return (self.net(x, torch.from_numpy(numbers).to(self.on)[None])[0].cpu() * UNITS).numpy()


class Lessons:
    """All parts of some recordings. The pictures stay on the disk, and new parts can come in while it learns."""

    def __init__(self, folders):
        self.folders, self.parts, self.size = [HERE / "recordings" / f for f in folders], {}, 0
        self.fresh()

    def fresh(self):
        for folder in self.folders:
            for f in sorted(folder.glob("*.npz")):
                if f in self.parts or f.name.endswith(".tmp.npz"):
                    continue
                with np.load(f) as z:
                    self.parts[f] = z["numbers"], z["todo"], z["tries"], np.memmap(str(f)[:-4] + ".jpgs", np.uint8, "r")
        self.numbers, self.todo, self.tries = [np.concatenate([p[k] for p in self.parts.values()]) for k in range(3)]
        self.of = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(self.parts.values())])
        self.jpgs, self.size = [p[3] for p in self.parts.values()], len(self.numbers)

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
    soft = torch.nn.functional.avg_pool2d(x.flatten(0, 1), 3, 1, 1).view_as(x)
    x = torch.lerp(x, soft, 1.6 * some(*n, 1, 1, 1) - .4)  # below 0 it is sharper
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
    out = HERE / "runs" / (args.out or args.name[0])
    out.mkdir(parents=True, exist_ok=True)
    lessons = Lessons(args.name)
    saved = torch.load(args.go_on / "touch.pt", map_location="cpu", weights_only=True) if args.go_on else None
    scale = saved["scale"] if saved else torch.from_numpy(np.stack([lessons.numbers.mean(0), lessons.numbers.std(0) + .05]))
    net = Touch(scale, not saved).cuda().to(memory_format=torch.channels_last)
    if saved:
        net.load_state_dict(saved["net"])
    groups = [dict(params=[p for q, p in net.named_parameters() if q.startswith("eyes") == eyes and p.requires_grad], lr=args.rate * (.3 if eyes else 1)) for eyes in (True, False)]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2, fused=True)
    first, units, pool = [g["lr"] for g in groups], UNITS.cuda(), ThreadPoolExecutor(5)
    print(f"{lessons.size} lessons, {sum(p.numel() for p in net.parameters()) / 1e6:.0f} million numbers to learn", flush=True)

    def batch(i):
        return np.stack([lessons.pictures(k) for k in i]), lessons.numbers[i], lessons.todo[i]

    def draw():
        return [pool.submit(batch, np.random.randint(0, lessons.size, args.batch // 4)) for _ in range(4)]
    net.train()
    t0, step, losses, ready = time.time(), 0, [], [draw() for _ in range(3)]
    while (share := (time.time() - t0) / 60 / args.minutes) < 1:
        step += 1
        for g, lr in zip(opt.param_groups, first):
            g["lr"] = lr * min(step / 300, .02 + .98 * (1 + math.cos(math.pi * share)) / 2)
        parts = [f.result() for f in ready.pop(0)]
        ready.append(draw())
        x, numbers, todo = [torch.from_numpy(np.concatenate(p)).pin_memory().cuda(non_blocking=True) for p in zip(*parts)]
        x = another_light(x.flip(-1).permute(0, 1, 4, 2, 3).half() / 255)
        numbers = numbers + torch.randn_like(numbers) * scale[1].cuda() * .02
        with torch.autocast("cuda", torch.bfloat16):
            said = net(x, numbers)
        off = (said.float() - todo / units).abs()
        loss = off.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        losses.append(off.detach().mean((0, 1)))
        if step % 200 == 0:
            each = (torch.stack(losses[-200:]).mean(0) * units).tolist()
            print(f"{time.strftime('%H:%M:%S')} step {step}, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB, off by {torch.stack(losses[-200:]).mean():.4f}: " + " ".join(f"{e:.2f}" for e in each)
                  + f" (mm, mm, mm, deg, deg, mm), {(time.time() - t0) / step * 1000:.0f} ms a step, {lessons.size} lessons, {args.minutes * (1 - share):.0f} minutes to go", flush=True)
        if step % 500 == 0:
            lessons.fresh()
            keep(net, out, args)
    keep(net, out, args)


def keep(net, out, args):
    torch.save(dict(net=net.state_dict(), scale=net.scale.cpu()), out / "touch.tmp")
    (out / "touch.tmp").replace(out / "touch.pt")
    (out / "from.json").write_text(json.dumps(vars(args) | dict(go_on=str(args.go_on)), default=str))


if __name__ == "__main__":
    main()
