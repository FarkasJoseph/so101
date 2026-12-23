"""Mini pi1: one transformer that looks at the table, reads the instruction, says what it is doing, and moves the arm.

    pictures + joint angles + instruction + the step it is on        noise
                         |                                             |
                  [ the backbone ]  <------- attends ------  [ the generation expert ]
                         |                                             |
                  the next word                  the next 16 actions, the picture 1.6 s from now

Both halves run through the same layers side by side. Each has its own weights, and the expert also attends to everything
the backbone is thinking. Nothing here starts from someone else's weights.

Words are predicted one after another, as in any language model. Actions and future frames come from flow matching: start
from noise, and let the model say which way to move, a few small steps at a time, until it is an action or a picture.
Time tau runs from 0 (all noise) to 1 (all data): x = (1 - tau) * noise + tau * data, so the way to move is data - noise.

From the pi1 paper: words, actions and future frames learned together; the model saying its step before it acts; frames
that may look at the actions but never the reverse, so the frames can be left out when it drives the arm; frames learned
mostly from heavy noise; one time signal for all layers with a small offset for each.
Not the same: PI stops the expert's gradient at the backbone, to protect a language model that is already good, and teaches
the backbone actions written as words instead. Ours starts from nothing, so the gradient goes through. PI predicts video,
compressed by another network; ours is one small picture in plain pixels. And there is no value expert.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from data import ANSWER, ASK, CHUNK, ID, STEP, WORDS

DRAWS = 4  # noises for each robot sample. Most of the action gradient's randomness comes from them, and they are cheap


@dataclass
class Config:
    width: int = 256  # of the backbone
    expert: int = 192  # of the generation expert
    depth: int = 6
    heads: int = 4
    frame: tuple = (48, 64)  # the future frame's height and width
    patch: int = 8  # its patches


class Half(nn.Module):
    """One half's weights in one layer. The expert's are steered by tau: it scales, shifts and gates what each part does."""

    def __init__(self, c, width, steered):
        super().__init__()
        self.h = c.heads
        self.n1, self.n2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * c.width, bias=False), nn.Linear(c.width, width, bias=False)
        self.qn, self.kn = nn.RMSNorm(c.width // c.heads), nn.RMSNorm(c.width // c.heads)
        self.up, self.down = nn.Linear(width, 4 * width, bias=False), nn.Linear(2 * width, width, bias=False)
        self.offset = nn.Parameter(torch.zeros(6, 1, 1, width)) if steered else None

    def before(self, x, steer=None):
        """Queries, keys and values for this half's tokens."""
        y = self.n1(x)
        if steer is not None:
            y = y * (1 + steer[0] + self.offset[0]) + steer[1] + self.offset[1]
        q, k, v = self.qkv(y).unflatten(-1, (self.h, -1)).transpose(1, 2).chunk(3, -1)
        return self.qn(q), self.kn(k), v

    def after(self, x, a, steer=None):
        """Adds what attention found, then the feed-forward part."""
        s = None if steer is None else steer + self.offset
        a = self.out(a.transpose(1, 2).flatten(2))
        x = x + (a if s is None else a * (1 + s[2]))
        y = self.n2(x)
        g, u = self.up(y if s is None else y * (1 + s[3]) + s[4]).chunk(2, -1)
        y = self.down(F.silu(g) * u)
        return x + (y if s is None else y * (1 + s[5]))


class Eyes(nn.Module):
    """A small convolutional net, trained from scratch: every 16 x 16 pixels become one token."""

    def __init__(self, width):
        super().__init__()
        sizes = [3, 48, 96, 192, width]
        self.net = nn.Sequential(*[m for a, b in zip(sizes, sizes[1:]) for m in (nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(8, b), nn.SiLU())],
                                 nn.Conv2d(width, width, 1))

    def forward(self, pic):
        return self.net(pic.permute(0, 3, 1, 2) / 127.5 - 1).flatten(2).transpose(1, 2)


class MiniPi(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        w, e, (h, v), p = c.width, c.expert, c.frame, 3 * c.patch ** 2
        place = lambda n, width: nn.Parameter(torch.randn(n, width) * .02)
        self.eyes, self.front_place, self.wrist_place = Eyes(w), place(48, w), place(16, w)
        self.words, self.ask_place, self.say_place = nn.Embedding(len(WORDS), w), place(ASK, w), place(ANSWER, w)
        self.joints = nn.Sequential(nn.Linear(6, w), nn.SiLU(), nn.Linear(w, w))
        self.act_in, self.act_place, self.act_out = nn.Linear(6, e), place(CHUNK, e), nn.Linear(e, 6)
        self.pic_in, self.pic_place, self.pic_out = nn.Linear(2 * p, e), place(h * v // c.patch ** 2, e), nn.Linear(e, p)
        self.steer = nn.Sequential(nn.Linear(64, e), nn.SiLU(), nn.Linear(e, e), nn.SiLU(), nn.Linear(e, 6 * e))
        self.back = nn.ModuleList(Half(c, w, False) for _ in range(c.depth))
        self.gen = nn.ModuleList(Half(c, e, True) for _ in range(c.depth))
        self.end_w, self.end_e = nn.RMSNorm(w), nn.RMSNorm(e)
        self.speak = nn.Linear(w, len(WORDS), bias=False)
        self.speak.weight = self.words.weight  # the same table reads and writes words
        nn.init.normal_(self.words.weight, std=.02)
        nn.init.zeros_(self.steer[-1].weight)
        nn.init.zeros_(self.steer[-1].bias)
        self.register_buffer("freq", torch.exp(torch.linspace(0, 6.5, 32)), persistent=False)

    # --- tokens ---

    def context(self, front, ask, wrist=None, state=None, say=None):
        """The backbone's tokens, which of them are real, and how many come before the words it says."""
        yes = lambda n: torch.ones(len(front), n, dtype=torch.bool, device=front.device)
        parts, real = [self.eyes(front) + self.front_place], [yes(len(self.front_place))]
        if wrist is not None:
            parts += [self.eyes(wrist) + self.wrist_place, self.joints(state)[:, None]]
            real.append(yes(len(self.wrist_place) + 1))
        parts.append(self.words(ask) + self.ask_place)
        real.append(ask > 0)
        before = sum(p.shape[1] for p in parts)
        if say is not None:  # each word is predicted from the ones before it, the first from <pad>
            parts.append(self.words(F.pad(say, (1, -1))) + self.say_place[:say.shape[1]])
            real.append(yes(say.shape[1]))
        return torch.cat(parts, 1), torch.cat(real, 1), before

    def patches(self, pic):
        x = F.interpolate(pic.permute(0, 3, 1, 2) / 127.5 - 1, self.c.frame, mode="area")
        return F.unfold(x, self.c.patch, stride=self.c.patch).transpose(1, 2)

    def noisy(self, actions=None, frame=None):
        """The expert's tokens and how tau steers them. actions: a list of (noisy actions, tau), each blind to the others.
        frame: (noisy patches beside those of the frame now, tau)."""
        parts = [(self.act_in(x) + self.act_place, tau) for x, tau in actions or []]
        parts += [(self.pic_in(frame[0]) + self.pic_place, frame[1])] if frame else []
        tau = torch.stack([t for _, t in parts], 1)[..., None] * self.freq
        s = self.steer(torch.cat([tau.sin(), tau.cos()], -1))
        s = torch.cat([s[:, i:i + 1].expand(-1, tok.shape[1], -1) for i, (tok, _) in enumerate(parts)], 1)
        return torch.cat([tok for tok, _ in parts], 1), s.unflatten(-1, (6, -1)).permute(2, 0, 1, 3)

    # --- the layers ---

    def run(self, x, real, before, y=None, steer=None, draws=0):
        """Every layer, both halves. Pictures and instruction see each other; a spoken word sees what came before it; the
        expert sees all of that. Each of the `draws` of actions sees itself; frame patches see the first draw and frame."""
        a, b = x.shape[1], 0 if y is None else y.shape[1]
        see = torch.ones(a + b, a + b, dtype=torch.bool, device=x.device)
        see[:before, before:] = False
        see[before:a, before:] = see[before:a, before:].tril()
        for i in range(a, a + draws * CHUNK, CHUNK):
            see[i:i + CHUNK, a:i] = see[i:i + CHUNK, i + CHUNK:] = False
        see[a + draws * CHUNK:, a + CHUNK:a + draws * CHUNK] = False
        see = (see & F.pad(real, (0, b), value=True)[:, None])[:, None]
        for back, gen in zip(self.back, self.gen):
            q, k, v = back.before(x)
            if b:
                q, k, v = (torch.cat(z, 2) for z in zip((q, k, v), gen.before(y, steer)))
            o = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=see)
            x = back.after(x, o[:, :, :a])
            if b:
                y = gen.after(y, o[:, :, a:], steer)
        return self.end_w(x), self.end_e(y) if b else None

    # --- learning ---

    def losses(self, batch, video=True, reason=True):
        """One number for each thing there is to learn: answers, steps, actions, future frames."""
        out, steps, frames = {}, [], []
        spoken = lambda x, before, say: F.cross_entropy(self.speak(x[:, before:]).float().flatten(0, 1), say.flatten(), ignore_index=0)
        if "web" in batch:
            b = batch["web"]
            x, real, before = self.context(b["front"], b["ask"], say=b["answer"])
            out["answers"] = spoken(self.run(x, real, before)[0], before, b["answer"])
        for kind in ("robot", "hand"):
            if kind not in batch or kind == "hand" and not (video or reason):
                continue
            b, actions, frame, y, steer = batch[kind], [], None, None, None
            n, gpu = len(b["front"]), b["front"].device
            x, real, before = self.context(b["front"], b["ask"], b.get("wrist"), b.get("state"), b["step"] if reason else None)
            if kind == "robot":
                u = (torch.arange(DRAWS, device=gpu) / DRAWS + torch.rand(n, 1, device=gpu)) % 1
                tau = 1 - .999 * u ** (1 / 1.5)  # mostly noisy, like pi0: Beta(1.5, 1), spread evenly over the draws
                noise = torch.randn(n, DRAWS, CHUNK, 6, device=gpu)
                way = b["action"][:, None] - noise
                x_tau = noise + way * tau[..., None, None]
                actions = [(x_tau[:, i], tau[:, i]) for i in range(DRAWS)]
            if video:
                now, soon = self.patches(b["front"]), self.patches(b["future"])
                late = torch.sigmoid(torch.randn(n, device=gpu) * .8 - .8)  # noisier still
                noise = torch.randn_like(soon)
                frame = torch.cat([noise + (soon - noise) * late[:, None, None], now], -1), late
            if actions or frame:
                y, steer = self.noisy(actions, frame)
            x, y = self.run(x, real, before, y, steer, len(actions))
            if reason:
                steps.append(spoken(x, before, b["step"]))
            if actions:
                e = (self.act_out(y[:, :DRAWS * CHUNK]).float().view_as(way) - way) ** 2
                out["actions"] = (e.mean((1, 3)) * b["mask"]).sum() / b["mask"].sum()
            if video:  # guesses the clean picture, scored as a direction ("Back to basics", arXiv 2511.13720)
                guess = self.pic_out(y[:, -soon.shape[1]:]).float()
                frames.append((((guess - soon) / (1 - late[:, None, None]).clamp(min=.05)) ** 2).mean((1, 2)))
        if steps:
            out["steps"] = torch.stack(steps).mean()
        if frames:
            out["frames"] = torch.cat(frames).mean()
        return out

    # --- using it ---

    @torch.no_grad()
    def say(self, front, ask, wrist=None, state=None, length=STEP):
        """What the model says, the likeliest word each time: the step it is on, or with length=ANSWER an answer."""
        out = torch.zeros(len(front), length, dtype=torch.long, device=front.device)
        for i in range(length):
            x, real, before = self.context(front, ask, wrist, state, out)
            word = self.speak(self.run(x, real, before)[0][:, before + i]).argmax(-1)
            out[:, i] = word * (out[:, :i] != ID["<end>"]).all(1)  # nothing more once it has said <end>
        return out

    @torch.no_grad()
    def act(self, front, wrist, state, ask, step=None, steps=10):
        """The next CHUNK actions, in the model's units (data.decode turns them into joint goals)."""
        x, real, before = self.context(front, ask, wrist, state, step)
        a = torch.randn(len(front), CHUNK, 6, device=front.device)
        for i in range(steps):
            y, steer = self.noisy([(a, torch.full((len(a),), i / steps, device=a.device))])
            a = a + self.act_out(self.run(x, real, before, y, steer, 1)[1]).float() / steps
        return a

    @torch.no_grad()
    def imagine(self, front, ask, wrist=None, state=None, step=None, actions=None, steps=20):
        """The table 1.6 s from now as the model expects it, given what it is about to do (n, height, width, 3; 0 to 1)."""
        x, real, before = self.context(front, ask, wrist, state, step)
        now, one = self.patches(front), torch.ones(len(front), device=front.device)
        f = torch.randn_like(now)
        for i in range(steps):
            y, steer = self.noisy([] if actions is None else [(actions, one)], (torch.cat([f, now], -1), one * i / steps))
            guess = self.pic_out(self.run(x, real, before, y, steer, int(actions is not None))[1][:, -f.shape[1]:]).float()
            f = f + (guess - f) / (steps - i)
        f = F.fold(f.transpose(1, 2), self.c.frame, self.c.patch, stride=self.c.patch)
        return (f.permute(0, 2, 3, 1) / 2 + .5).clamp(0, 1)
