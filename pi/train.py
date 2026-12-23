"""Trains the mini pi1: `uv run train.py full`, or a version with one part changed, to see what that part is worth.

    full      robot, hand and web data together from the first step: "action-native"
    bolted    the same samples in another order: hand and web first, then the robot with a little of the others, the way
              most robot models are made from a finished vision-language model
    novideo   never asked to draw the future
    noreason  never says which step it is on
    robot     the robot's data and nothing else

Every version sees the same number of robot samples. Writes runs/<name>/model.pt and log.csv.
"""
import argparse
import time

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import data as D
import model as M
import world as W

MIX = {"full": [(1, 1 / 2, 1 / 4, 1 / 4)], "robot": [(1, 1 / 2, 0, 0)],  # (share of the steps, then of the batch: robot, hand, web)
       "bolted": [(.4, 0, 1 / 2, 1 / 2), (.6, 5 / 6, 1 / 12, 1 / 12)]}
RUNS = W.ROOT / "runs"


def rate(x):
    """Learning rate over the run, x from 0 to 1: a short warmup, a long flat part, a slide down to a twentieth."""
    return min(1, x / .02, .05 + .95 * (.5 + .5 * torch.cos(torch.tensor(max(0., x - .5) / .5 * torch.pi)).item()))


def train(version, steps, seed=0, batch=192, robot=2000, lr=5e-4, name=None, config=M.Config(), log_every=50):
    out = RUNS / (name or f"{version}-{seed}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net = M.MiniPi(config).cuda()
    ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(.999))  # the running average of the weights is what drives the arm
    net.run, net.eyes.net = (torch.compile(f, dynamic=False) for f in (net.run, net.eyes.net))  # 1.5x faster; dynamic shapes want MSVC
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01, betas=(.9, .95), fused=True)
    options = {"video": version != "novideo", "reason": version != "noreason"}
    done, log, began = 0, open(out / "log.csv", "w"), time.time()
    print("step,samples_per_s,answers,steps,actions,frames", file=log)
    for stage, (share, *mix) in enumerate(MIX.get(version, MIX["full"])):
        batches = D.Batches({k: round(batch * x) for k, x in zip(("robot", "hand", "web"), mix)}, seed * 10 + stage,
                            future=options["video"], robot=robot)
        until = done + round(steps * share)
        total, since, t = {}, 0, time.time()
        while done < until:
            for g in opt.param_groups:
                g["lr"] = lr * rate(done / steps)
            with torch.autocast("cuda", torch.bfloat16):
                loss = net.losses(next(batches), **options)
            sum(loss.values()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
            done, since = done + 1, since + 1
            ema.update_parameters(net)
            for k, v in loss.items():
                total[k] = total.get(k, 0) + v.detach()
            if done % log_every == 0 or done == until:
                mean = {k: (v / since).item() for k, v in total.items()}
                speed = since * batch / (time.time() - t)
                print(done, round(speed), *[f"{mean[k]:.4f}" if k in mean else "" for k in ("answers", "steps", "actions", "frames")], sep=",", file=log, flush=True)
                if done % (20 * log_every) == 0 or done == until:
                    print(f"{out.name} step {done}/{steps}, {(time.time() - began) / 60:.1f} min, {speed:.0f} samples/s,", {k: round(v, 3) for k, v in mean.items()}, flush=True)
                total, since, t = {}, 0, time.time()
            if done % 5000 == 0 or done == steps:
                torch.save({"model": ema.module.state_dict(), "config": config, "stats": batches.stats, "version": version, "steps": done, **options}, out / "model.pt")
        del batches
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version", choices=["full", "bolted", "novideo", "noreason", "robot"])
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=192, help="a multiple of 96")
    ap.add_argument("--robot", type=int, default=2000, help="how many of the robot's episodes to use (0: all)")
    ap.add_argument("--name", help="folder under runs/")
    train(**vars(ap.parse_args()))
