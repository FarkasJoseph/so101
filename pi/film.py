"""Films a trained mini pi1 at work: `uv run film.py runs/full-0/model.pt`. Each frame has the table, what the model sees,
what it says it is doing, and the picture it expects 1.6 s from now. Writes film.mp4 and film.gif beside the model.
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import data as D
import evaluate as E
import render
import world as W

BIG, SIDE = (512, 384), 176  # pixels: the table, and the column beside it


def words(ids):
    return " ".join(D.WORDS[i] for i in ids.tolist() if i > 1)


def frame(big, front, wrist, dream, ask, says, done, font):
    """One table's frame: numpy pictures and two lines of text."""
    pic = Image.new("RGB", (BIG[0] + SIDE, BIG[1] + 54), "white")
    pic.paste(Image.fromarray(big), (0, 54))
    text, y = ImageDraw.Draw(pic), 54
    for label, p in (("sees", front), ("sees, from the wrist", wrist), ("expects in 1.6 s", dream)):
        h = 108 if label.startswith("sees,") else 132 * 3 // 4
        w = h if label.startswith("sees,") else 132
        text.text((BIG[0] + 12, y + 2), label, "#666666", font[13])
        pic.paste(Image.fromarray(cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST)), (BIG[0] + 12, y + 20))
        y += h + 26
    text.text((8, 5), ask, "#191919", font[17])
    text.text((8, 29), "done" if done else says and f"it says: {says}", "#008a17" if done else "#257de0", font[17])
    return np.asarray(pic)


def film(file, kinds, n, execute, seed, columns):
    policy, tables = E.Policy(file), E.Tables(kinds, n, seed)
    font = {s: ImageFont.truetype("segoeui.ttf", s) for s in (13, 17)}
    small, big = render.Renderer(len(tables)), render.Renderer(len(tables), front=BIG, smooth=4)
    out = Path(file).parent / "film.mp4"
    size, pipe = None, None
    asks, tail = [words(a) for a in tables.ask], 0
    while tail < 8:
        q = tables.qpos()
        front, wrist = (p.clone() for p in small(q, tables.spots, tables.cubes, tables.pads))
        actions, step = policy(front, wrist, q[:, :6], tables.ask)
        with torch.autocast("cuda", torch.bfloat16):
            encoded = D.encode(actions, q[:, :6], policy.stats)
            dream = (policy.net.imagine(front, tables.ask, wrist, q[:, :6], step, encoded) * 255).byte().cpu().numpy()
        for k in range(execute):
            pics = big(tables.qpos(), tables.spots, tables.cubes, tables.pads)[0].cpu().numpy()
            done = [all(tables.placed(i)) for i in range(len(tables))]
            cells = [frame(pics[i], front[i].cpu().numpy(), wrist[i].cpu().numpy(), dream[i], asks[i],
                           "" if step is None else words(step[i]), done[i], font) for i in range(len(tables))]
            cells += [np.full_like(cells[0], 255)] * (-len(cells) % columns)
            whole = np.concatenate([np.concatenate(cells[i:i + columns], 1) for i in range(0, len(cells), columns)])
            if pipe is None:
                size = f"{whole.shape[1]}x{whole.shape[0]}"
                pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(W.HZ), "-i", "-",
                                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)
            pipe.stdin.write(whole.tobytes())
            tables.move(actions[:, k:k + 1].cpu().numpy())
            tail += not any(tables.running(i) for i in range(len(tables)))
    pipe.stdin.close()
    pipe.wait()
    gif = "fps=10,scale='min(960,iw)':-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", gif, str(out.with_suffix(".gif"))], check=True)
    print(f"{out}, {size}, {sum(all(tables.placed(i)) for i in range(len(tables)))} of {len(tables)} done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--kinds", nargs="+", default=["seen", "new pair", "new cube", "three"], choices=E.KINDS)
    ap.add_argument("-n", type=int, default=1, help="tables of each kind")
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--columns", type=int, default=2)
    args = ap.parse_args()
    film(args.file, args.kinds, args.n, args.execute, args.seed, args.columns)
