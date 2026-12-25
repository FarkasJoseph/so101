"""Teaches SmolVLA what demo() recorded:   uv run --project vla vla/train.py play

SmolVLA is a small language model that can see, and a network beside it that turns what the first one makes of the pictures and
the sentence into the next 50 goals for the arm. Only the second one learns here. What the first one's eyes make of a picture
stays the same all the time, so that is worked out once, before the training. It all happens on this computer.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks

from dataset import film
from demo import CAMERAS, SIZE

HERE = Path(__file__).parent
EVERY = 2  # it starts from every second picture: the one between looks the same
DRAWS = 4  # how often it practises on each: every time with other noise in the goals, for it to take out


def load(folder):
    """The recordings: what was asked, the pictures' files and [frames, where it was and what it was told, 6 numbers]."""
    return [(json.loads((one / "ask.json").read_text()), [one / f"{c}.mp4" for c in CAMERAS], torch.tensor(np.load(one / "arm.npy"), dtype=torch.float32))
            for one in sorted(folder.iterdir()) if (one / "ask.json").exists()]  # that is written last


def make(asks, rows):
    """SmolVLA, for this arm's numbers. Its own scale is learned from the recordings."""
    base = snapshot_download("lerobot/smolvla_base")
    config = PreTrainedConfig.from_pretrained(base)
    picture = PolicyFeature(FeatureType.VISUAL, (3, SIZE[1], SIZE[0]))
    config.input_features = {"observation.state": PolicyFeature(FeatureType.STATE, (6,)), **{f"observation.images.{c}": picture for c in CAMERAS}}
    config.output_features, config.device = {"action": PolicyFeature(FeatureType.ACTION, (6,))}, "cuda"
    stats = {k: {"mean": rows[:, i].mean(0), "std": rows[:, i].std(0) + 1e-3} for i, k in enumerate(("observation.state", "action"))}
    net = SmolVLAPolicy.from_pretrained(base, config=config)
    m = net.model
    with torch.no_grad():  # it learned from arms calibrated the old way, that counted shoulder_lift and wrist_roll backwards
        for w in (m.state_proj.weight.T, m.action_in_proj.weight.T, m.action_out_proj.weight, m.action_out_proj.bias):
            w[[1, 4]] *= -1
    return net, *make_pre_post_processors(config, dataset_stats=stats), stats


@torch.no_grad()
def look(net, files):
    """What its eyes make of every second picture: [pictures, cameras, 64, 960]."""
    out = []
    for file in files:
        some, seen = [], []
        for i, im in enumerate([*film(file), None]):
            if im is not None and i % EVERY == 0:
                some.append(torch.tensor(im.copy()).permute(2, 0, 1))
            if len(some) == 16 or im is None and some:
                batch = {f"observation.images.{CAMERAS[0]}": torch.stack(some).cuda()}
                seen.append(net.model.vlm_with_expert.embed_image(net.prepare_images(batch)[0][0]).to(torch.bfloat16).cpu())
                some = []
        out.append(torch.cat(seen))
    return torch.stack(out, 1)


def miss(model, views, words, mask, state, goals):
    """How far it is off (squared), as SmolVLA's own forward() has it. But the half that sees and reads runs once for all DRAWS."""
    with torch.no_grad():
        there = [torch.ones(len(state), dtype=torch.bool, device=state.device)] * len(CAMERAS)
        known, real, blocks = model.embed_prefix([*views.unbind(1)], there, words, mask, state)
        _, known = model.vlm_with_expert.forward(make_att_2d_masks(real, blocks), real.cumsum(1) - 1, None, [known, None], use_cache=True)
    known.batch_repeat_interleave(DRAWS)
    goals, real = goals.repeat_interleave(DRAWS, 0), real.repeat_interleave(DRAWS, 0)
    noise, t = torch.randn_like(goals), model.sample_time(len(goals), goals.device)
    mix = t[:, None, None]
    return (model.denoise_step(real, known, mix * noise + (1 - mix) * goals, t) - (noise - goals))[..., :6] ** 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", help="a folder in recordings/")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    out = HERE / "runs" / args.name
    if (out / "asks.json").exists():
        raise SystemExit(f"{out} is there already: move it, or delete it")
    out.mkdir(parents=True, exist_ok=True)
    demos = load(HERE / "recordings" / args.name)
    asks = sorted({ask for ask, *_ in demos})
    net, before, after, stats = make(asks, torch.cat([rows for *_, rows in demos]))
    chunk = net.config.chunk_size

    states, goals, which = [], [], []
    seen, size = open(out / "seen", "a+b", 0), 0  # on the disk: 12 GB for 250 recordings. After a run that was cut off it goes on from there
    scale = lambda x, k: (x - stats[k]["mean"]) / (stats[k]["std"] + 1e-8)  # as `before` will do it
    for n, (ask, files, rows) in enumerate(demos, 1):
        print(f"\rLooking at recording {n} of {len(demos)}", end="\n" * (n == len(demos)), flush=True)
        starts = torch.arange(0, len(rows), EVERY)
        was, size = size, size + len(starts) * len(CAMERAS) * 64 * 960 * 2
        if seen.seek(0, 2) < size:
            seen.truncate(was)
            seen.write(look(net, files).view(torch.uint8).numpy())
        ahead = starts[:, None] + torch.arange(chunk)
        states.append(scale(rows[starts, 0], "observation.state"))
        goals.append(scale(rows[ahead.clamp(max=len(rows) - 1), 1], "action"))  # after the end: stay there
        which += [asks.index(ask)] * len(starts)
    states, goals = [torch.nn.functional.pad(torch.cat(x), (0, 32 - 6)).cuda() for x in (states, goals)]  # it has room for bigger robots
    which = torch.tensor(which)

    def recall(i):
        """What its eyes made of picture i, from each camera."""
        seen.seek(i * len(CAMERAS) * 64 * 960 * 2)
        return torch.frombuffer(bytearray(seen.read(len(CAMERAS) * 64 * 960 * 2)), dtype=torch.bfloat16).view(len(CAMERAS), 64, 960)
    words = before({"observation.state": torch.zeros(len(asks), 6), "task": asks})
    words = [words[f"observation.language.{k}"] for k in ("tokens", "attention_mask")]

    net.model.vlm_with_expert.embed_image = lambda features: features  # they have been looked at
    net.model.vlm_with_expert.get_vlm_model().vision_model.cpu()
    net.model.state_proj.requires_grad_(False)  # it comes before the half that stays the same
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    learns = [p for p in net.parameters() if p.requires_grad]
    for p in learns:
        p.data = p.data.float()  # LeRobot keeps them in 16 bits, and small steps get lost in those
    opt = torch.optim.AdamW(learns, 1e-4, (.9, .95), weight_decay=1e-10, fused=True)
    warm = min(1000, args.steps // 10)
    rate = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, .025 + .975 * (1 + math.cos(math.pi * i / args.steps)) / 2))
    print(f"{len(which)} pictures of each camera, {sum(p.numel() for p in learns) / 1e6:.0f} million numbers to learn", flush=True)
    net.train()
    t0, losses = time.time(), []
    for step in range(1, args.steps + 1):
        i = torch.randint(len(which), (args.batch,))
        views, j, k = torch.stack([recall(n) for n in i.tolist()]).cuda(), i.cuda(), which[i].cuda()
        with torch.autocast("cuda", torch.bfloat16):
            loss = miss(net.model, views, words[0][k], words[1][k], states[j], goals[j]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learns, 10)
        opt.step(), rate.step(), opt.zero_grad()
        losses.append(loss.detach())
        if step % 200 == 0:
            each = (time.time() - t0) / step
            print(f"step {step}, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB, loss {torch.stack(losses[-200:]).mean():.4f}, {each:.2f} s a step, {each * (args.steps - step) / 60:.0f} minutes to go", flush=True)
        if step % 5000 == 0 or step == args.steps:
            for part in (net, before, after):
                part.save_pretrained(out)
            (out / "asks.json").write_text(json.dumps(asks))
    seen.close()
    (out / "seen").unlink()


if __name__ == "__main__":
    main()
