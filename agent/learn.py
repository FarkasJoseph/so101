"""What the arm learns from a job, beyond its notes. brain.py starts this once a job is over, and it goes on in the background while the arm is at the next one. An Opus reads what happened, and does two things:

- mend(): something went wrong because one of the arm's moves isn't good enough. Then it writes that move anew, also one that the arm was given in acts.py. The old one and the new one are tried on the same imagined desks.
- learn(): something new worked. Then it writes that down as a move, so that it does for other things too, and practises it on imagined desks with other sizes, places and weights. Or something that was asked for couldn't be done,
  because no move does it. Then it works one out in the same way.

What is worth keeping goes to moves/, and is used from then on. The version before stays there as NAME.before.

    uv run --project vla agent/learn.py logs/jobs/1798478401.json --port 8033      by hand, for a job from that file: {system, story, programs: [[program, belief, what came of it], ...]}, or {system, wish, programs} for a wish

A new move says in its docstring what has to be so before and what is so afterwards, as Python:

    def turn_over(n):
        '''Turns number n upside down in the jaws and leaves it standing.
        needs: t["stands"] and 55 < t["long"] < 125
        gives: t["stands"] and t["top"] != was["top"]'''

So it is known what it is good for before it is tried, and whether it has worked once it is over: see so().
"""
import argparse
import ast
import asyncio
import copy
import json
import os
import re
import socket
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # or numpy and scipy set 1.4 GB aside

import numpy as np
from mcp.client import Client

from brain import LOG, Imagination, Mind, answer_in, in_words, shaken
from record import Known

HERE = Path(__file__).parent
DESKS = 24  # imagined ones for each try of a move
GOOD = .75  # of them where it has to work, to be kept
DONE = .35  # the same for what the arm has done already: the copy knows what can be reached, but is often wrong about what holds
ROUNDS = 6  # so often it is written, and twice as often as long as that makes it better
IDEAS = 10  # so often it can imagine up to six ways before it writes a move, or writes it anew
TURN = 8035  # a port that only one of these has at a time, so that they come one after the other
SIZES = .5, 1.5  # times as large as what it was made for
RULES = """- It works for every thing for which that can work, wherever it is and however large. So it takes places and sizes from numbered(n) and from what the hand feels, and works out heights and openings from them. No number from today's desk stands in it. What has proved itself on the arm stays: the order of things, how the hand gets away, how much room it leaves.
- What your moves do already it leaves to them. It is short, 40 lines or so: what hardly ever happens raises RuntimeError, and isn't seen to.
- Into it goes what you had to find out by trying, like how the thing has to be held, how high and how fast. What a person decides is an argument, with today's way as its default: with which thing, where, along which path, which way round, how often. Rather one argument that allows anything, like a list of points, than several that only allow today's pattern.
- numbered(n) is a dict: name; x, y, of its middle; long, wide, high, in mm, as it lies or stands (long is its height if it stands); stands and open, True if it does or is; tipped, True if it is open but has fallen over: turn is then where its open end points; hollow, True if it is open but upside down, and then it stands and its top is "down"; turn, in deg, for what lies: the way from its foot to its top end; top, only for what stands: "up" or "down". A thing's two ends can only be told apart by turn and top.
- If things aren't as it needs them it raises RuntimeError with the reason, before it takes anything. It returns the number that the thing has in the list afterwards.
- Its docstring says in at most 40 words what it does, for somebody who has never seen it. Then come two lines, each with one Python expression:
needs: what has to be so before
gives: what is so afterwards if it has worked
They know its arguments by name; t, the thing that the first argument is the number of, as a dict like numbered(n); things, the whole list by number; held, whether the jaws hold t. gives also knows was and before, which are t and things as they were. What the list doesn't say is None there. gives must not be so already before the move, or nobody can tell whether it has done anything.
- Nothing breaks in the imagination, but for real it does. So gives can also ask for t["pressed"]: how hard a finger has pressed on t at worst, in N, but for a wall that is pinched between both fingertips. What is thin or brittle, like a clear cup, cracks from about 8 N: jaws(0) presses with 10 to 45, jaws(0, gently=True) with less. (On the arm itself pressed is 0, since it can't feel that.)

It will be tried on {many} imagined desks with things of other shapes, from half to one and a half times the size, on half of them at any place that the arm reaches and turned any way, heavier, lighter, smoother and rougher, and with a list that is some mm wrong. Then you hear what came of that."""
WRITE = """The job is over. Maybe you have worked something out in it that the arm should have as a move of its own from now on. These are the programs that you wrote yourself, each with what lay on the desk when it began:
{told}

If one of them, or several in a row, have done something on the arm that none of your moves does, write that down as one function, so that you have it at once another day. What took you several tries counts most. Make it do that for other things and at other places too.{own}
If something that was asked for didn't come about because no move of yours does it, that counts more: work one out now that does. There is all the time to try it.
""" + RULES + """
Answer with one line of JSON and nothing else: {{"code": "def ...", "from": [3], "call": "turn_over(2)", "proved": true}}
from: which of the programs above began with the desk as this move needs it, several if it goes with the same call from there too. The jaws have to be empty there. call: what would have done the job from there: moves that bring the thing to where the new one can begin, if it takes any, and then the new one. proved: whether it has done that on the arm today.
Only if your moves do all of that already, {{"code": ""}}."""
OWN = """ If one of these, which you have worked out on other days, does nearly that, write that one anew under its name instead, so that it does both. Its old calls must still work.
{}"""
WISH = """Nobody wants anything right now, so there is time to learn a move that you don't have yet. It should do this: {wish}

These are the desks to try it on:
{told}

Write it as one function. Think about what the hand can reach, and what else could be touched on the way.
""" + RULES + """
Answer with one line of JSON and nothing else: {{"code": "def ...", "from": [0, 1], "call": "turn_over(2)"}}
from: which of these desks it is for, as many as you can. The jaws are empty there. call: what does it there: other moves first, if it takes any to bring the thing to where the new one can begin, and then the new one."""
FIRST = """
If you don't know yet how that can be done, or no longer believe in your way, find out first. Then answer with {"imagine": [[3, "..."], ...]} instead: up to six programs, each whole in itself, with the number of the desk above that it begins with. You hear what came of each, with pictures. Make them as different from each other as they can be: another place to hold the thing, pushing, rolling or turning it before it is held, holding it by what is strong in it, letting the desk or another thing help. What a move of yours does already it can do there too."""
DREAMT = """This came of them, with the sheets of six pictures in the same order:
{}

Go on like that, with what came nearest or with other ways, or write the move once you know how. Answer with one line of JSON as before, with "imagine" or with "code"."""
OTHER = """That was one way, and there is all the time. So don't leave it at that: which ways have nothing in common with it? Answer with {"imagine": [[3, "..."], ...]}, six of them. Only if you have gone through a dozen, and none gets anywhere, {"code": ""}."""
CAME = """{name}() has been tried on {many} imagined desks. It did what it gives on {good} of them.{why}
{table}
{sheets}
Mend what fails most often, at its cause. If it can't work for some things, let needs say so, but no tighter than that. Before it is kept it has to work on {least} of {many}, and its needs have to be met on at least half of the desks. Answer with the same line of JSON as before, with the whole function."""

CARD = """{name}() is kept. Another day you will only see its docstring, and the order may be for quite another thing or purpose. So say what carries over, from all that you have tried, also the ways that didn't work:
why: why it works, by what the things themselves do, so that one can tell whether it would with something else.
also: what else it would be good for, and with which arguments: other things, another surface or height, another purpose, or as one step of something larger. That is a guess, so it may be bold.
fails: when it goes wrong, and how one sees that coming.
At most 30 words each, with no place and no thing of today's desk. Answer with one line of JSON and nothing else: {{"why": "...", "also": "...", "fails": "..."}}"""


WRONG = """Not all of that job went as it should have. These are its programs, each with what came of it:
{told}

Some of the trouble may be the fault of your moves: the code of one of them did something that a better one wouldn't have done, and it will do so again. You can change that code. Which one would spare you the most another day?
Answer with one line of JSON and nothing else: {{"read": ["pour"]}}: those whose code you want to see, up to four. What only your own programs, the pictures or the desk were to blame for belongs in the notebook, and not here. If that is all, {{"read": []}}."""
CODE = """{code}

What is called there and isn't here is built in, or another move, whose code you get in the same way. Once you know what has to change, at the place that is to blame, answer with one line of JSON and nothing else:
{{"code": "def ...", "from": 3, "try": "..."}}
code: the whole function under its old name. Every call of it that worked has to work as before. Change only what is to blame, so that it is right for other things and at other places too. No number from today's desk stands in it.
from: the program above which began with the desk as your trial needs it.
try: a program for that desk that goes wrong with the old code, for the reason that it went wrong today, and goes through with yours. So it also does what comes next, or raises RuntimeError if something isn't as it has to be. It is tried in your imagination with both, on {many} desks like that one. There a cup only holds what the list says.
If nothing in the code is to blame after all, {{"code": ""}}."""
BOTH = """{why}
{table}
Answer with the same line of JSON as before, with the whole function and the trial, or {{"code": ""}} if it isn't worth more."""


def promises(doc, words=("needs", "gives")):
    """What such a docstring says has to be so before, and is so afterwards. None: it doesn't say."""
    return [found and found[1].strip() for found in (re.search(rf"^\s*{word}:(.+)$", doc or "", re.M) for word in words)]


def so(*what):
    """Is that so? See worth()."""
    return bool(worth(*what))


def worth(words, given, now, before, came=None):
    """What such an expression comes to, None if it can't be told. given: the move's arguments by name. now, before: the things by number, and what the jaws hold as "held". came: what the move has returned."""
    first = next(iter(given.values()), None)
    pick = lambda things, *numbers: Known(dict(pressed=0) | next((things[n] for n in numbers if type(n) is int and n in things), things.get("held") or {}))
    t = pick(now, came, first)
    things, was = [{n: Known(o) for n, o in list_.items() if n != "held"} for list_ in (now, before)]
    try:
        return eval(words, dict(np=np), given | dict(t=t, was=pick(before, first), things=things, before=was, held=bool(now.get("held")) and t == now["held"]))
    except Exception:
        return None


def moves(folder, counts=lambda file: "", which="*"):
    """All such moves, as brain.py tells them to the mind. counts: what is known of how often one has worked."""
    out = []
    for f in sorted(folder.glob(f"{which}.py")):
        skill = ast.parse(f.read_text("utf-8")).body[0]
        doc = ast.get_docstring(skill) if isinstance(skill, ast.FunctionDef) else None
        if promises(doc)[1]:
            out.append(f"{skill.name}({ast.unparse(skill.args)}): {' '.join(doc.split())} {counts(f)}".strip())
    return "\n".join(out)


def with_card(ask, code):
    """That move, with what carries over to other things in its docstring too."""
    skill = ast.parse(code).body[-1]
    said, doc = answer_in(ask(CARD.format(name=skill.name), ())) or {}, ast.get_docstring(skill, clean=False)
    lines = "".join(f"\n    {what}: " + " ".join(str(said[what]).replace("\\", "/").replace('"', "'").split()) for what in ("why", "also", "fails") if said.get(what))
    more = code.replace(doc, f"{doc.rstrip()}{lines}\n    ", 1)
    try:
        return more if promises(ast.get_docstring(ast.parse(more).body[-1])) == promises(doc) else code
    except SyntaxError:
        return code


def varied(belief, n, rng):
    """That desk, but with a larger or smaller thing for number n, and what the list says some mm wrong. The others all move together, so what stands in a row or lies in a heap still does. Every other time number n
    is anywhere, and turned any way."""
    state, near = copy.deepcopy(belief), rng.random() < .5
    t = next((t for k, t in state["things"].items() if str(k) == str(n)), None)
    others = [o for o in state["things"].values() if o is not t]
    turned, out, way = rng.uniform(-8, 8), rng.uniform(-20, 20), np.arctan2(sum(o["y"] for o in others), sum(o["x"] for o in others))

    def along(o):
        x, y = o["x"] + out * np.cos(way), o["y"] + out * np.sin(way)
        a = np.arctan2(y, x) + np.radians(turned)
        o.update(x=float(np.hypot(x, y) * np.cos(a)), y=float(np.hypot(x, y) * np.sin(a)), turn=o["turn"] + turned)
    for o in others:
        along(o)
    if t and near and (t.get("on") is not None or any(str(o.get("on")) == str(n) for o in others)):  # one of a heap
        along(t)
    elif t:
        long, wide = np.exp(rng.uniform(*np.log(SIZES), 2))
        deep = wide if abs(t["wide"] - t["high"]) < 3 else np.exp(rng.uniform(*np.log(SIZES)))
        kind = rng.choice(["as it was", "round", "square"])  # one that has the same shape, a rod, or a box
        made = t.get("parts") or [("square", t["wide"], t["high"], t["long"])]
        t.update(long=t["long"] * long, wide=t["wide"] * wide, high=t["high"] * deep)
        hollow = t.get("open") or t.get("tipped") or t.get("hollow")  # that it stays, and round
        if kind != "as it was" and not hollow:
            t["high"] = min(t["wide"], t["wide"] * rng.uniform(.4, 1.2)) if kind == "square" else t["wide"]
        t["parts"] = None if hollow else [(k, across * wide, high * deep, tall * long) for k, across, high, tall in made] if kind == "as it was" else [(kind, t["wide"], t["high"], t["long"])]
        t.pop("size", None)
        if not t.get("stands"):
            t["turn"] += rng.uniform(-40, 40) if near else rng.uniform(-180, 180)
        a, r = np.arctan2(t["y"], t["x"]), np.hypot(t["x"], t["y"])
        for _ in range(30):  # not on top of another one
            b, far = (a + np.radians(rng.uniform(-20, 20)), np.clip(r + rng.uniform(-30, 30), 150, 310)) if near else (np.radians(rng.uniform(-40, 70)), rng.uniform(150, 310))
            t.update(x=float(far * np.cos(b)), y=float(far * np.sin(b)))
            if all(np.hypot(o["x"] - t["x"], o["y"] - t["y"]) > (max(o["long"], o["wide"]) + max(t["long"], t["wide"])) / 2 + 5 for o in others):
                break
    return shaken(state, rng)


def written(programs):
    """The functions that the mind has written itself in that job and that its programs call, as source."""
    code = {name: source for _, belief, *_ in programs for name, source in belief.get("defined", {}).items() if "def " in source or "lambda" in source}
    return "\n\n".join(source for name, source in code.items() if any(re.search(rf"\b{name}\(", text) for text in (*(program for program, *_ in programs), *(other for k, other in code.items() if k != name))))


def practise(imagine, code, call, beliefs, many, first=0, at_once=3):
    """[{ok, state, ...what the imagination says}] for as many desks like one of those. ok: whether the move did what it gives, None if it wasn't for that desk, or never began."""
    name, n = ast.parse(code).body[-1].name, None
    for node in ast.walk(ast.parse(call)):  # the thing that it is about
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == name and node.args and isinstance(node.args[0], ast.Constant):
            n = node.args[0].value

    def one(seed):
        state = varied(beliefs[seed % len(beliefs)], n, np.random.default_rng(seed))
        came = imagine(state | dict(skill={name: code}), call)
        tries = [(went, idle) for what, went, idle in came.get("trials", []) if what == name]
        return came | dict(ok=tries[-1][0] if tries else None, idle=bool(tries) and tries[-1][1], state=state, n=n)
    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(one, range(first, first + many)))


def row(r):
    """One desk of those, in a line."""
    t = r["state"]["things"].get(str(r["n"])) or r["state"]["things"].get(r["n"]) or {}
    what = f"{t.get('long', 0):.0f} x {t.get('wide', 0):.0f} x {t.get('high', 0):.0f} mm at ({t.get('x', 0):.0f}, {t.get('y', 0):.0f})"
    if r["ok"]:
        return f"{what}: worked" + f". Pressed at worst: {r['pressed']}"[:120] * bool(r.get("pressed"))
    said = [line for line in (r.get("said") or r.get("error") or "").splitlines() if line.strip()]
    return f"{what}: {'not for that' if r['ok'] is None else 'FAILED'}. {' | '.join(said[-2:])[:260]}" + (f" | {' | '.join(r['story'][-3:])}"[:300] + f" | Pressed at worst: {r.get('pressed')}"[:120] * bool(r.get("pressed")) if r.get("story") and r["ok"] is False else "")


def through(came):
    """Whether a program has gone through to its end, in the imagination."""
    return "said" in came and "The program ended there" not in came["said"]


def mend(ask, imagine, programs, sources, note=print):
    """Writes one of the arm's moves anew, if that is to blame for something that went wrong. ask, imagine and programs: as for learn(). sources: {name: code} of all its moves. It is worth keeping if a program that shows the fault goes
    through with it, and all that went well in this job still does."""
    if all(came.startswith("worked") for _, _, came in programs):
        return None
    said = answer_in(ask(WRONG.format(told=f"{written(programs)}\n\n".lstrip() + "\n".join(f"{i}. {program}\n   {came}" for i, (program, _, came) in enumerate(programs))), ())) or {}
    for again in range(ROUNDS):
        while (names := said.get("read")) and not said.get("code"):
            said = answer_in(ask(CODE.format(code="\n\n".join(sources.get(name, f"# {name}() is built in") for name in names[:4]), many=DESKS // 2), ())) or {}
        if not (code := said.get("code")):
            return None
        try:
            name = ast.parse(code).body[-1].name
            belief, old, _ = programs[said["from"]][1], sources[name], ast.parse(trial := said["try"])
        except Exception as no:
            said = answer_in(ask(f"That can't be tried: {no!r}. The same line of JSON again, put right.", ())) or {}
            continue

        def both(jobs):
            """[(what comes of it with the new one, and with the old one)] for each program and desk."""
            with ThreadPoolExecutor(3) as pool:
                came = [*pool.map(lambda job: imagine(job[1] | dict(skill={name: job[2]}), job[0]), [(program, desk, source) for program, desk in jobs for source in (code, old)])]
            return [*zip(came[::2], came[1::2])]
        began, desks = time.time(), [(trial, belief), *((trial, varied(belief, None, np.random.default_rng(seed))) for seed in range(1, DESKS // 2))]
        seen = both(desks[:3])
        if sum(through(a) for a, _ in seen) > 1:  # else it is told of these at once
            seen += both(desks[3:])
        good, before = (sum(map(through, side)) for side in zip(*seen))
        note(f"{name}: goes through its trial on {good} of {len(seen)} imagined desks, the old one on {before}, in {time.time() - began:.0f} s")
        why = f"Your trial has gone through with your code on {good} of {len(seen)} imagined desks, and with the old one on {before}. It has to on {GOOD:.0%} of {len(desks)}."
        if good >= GOOD * len(desks):
            uses = {name}  # and what calls that, and so on
            while more := {other for other, source in sources.items() if other not in uses and any(re.search(rf"\b{use}\(", source) for use in uses)}:
                uses |= more
            others = both([(program, desk) for program, desk, came in programs if came.startswith("worked") and any(re.search(rf"\b{use}\(", program) for use in uses)][-8:])
            lost = [pair for pair in others if through(pair[1]) and not through(pair[0])]
            note(f"{name}: of {len(others)} programs that went well with the old one in this job, {len(others) - len(lost)} still do")
            if len(lost) <= len(others) // 8:
                return code, good, len(seen)
            seen, why = lost, f"Your trial goes through. But {len(lost)} of {len(others)} other programs that went well today don't with your code any more:"
        last = lambda came: " | ".join([line for line in (came.get("said") or came.get("error") or "nothing").splitlines() if line.strip()][-2:])[:260]
        said = answer_in(ask(BOTH.format(why=why, table="\n".join(f"yours: {'went through' if through(a) else last(a)}. The old one: {'went through' if through(b) else last(b)}" for a, b in seen)), ())) or {}


def learn(ask, imagine, programs, sources, note=print, wish=""):
    """ask(text, pictures): the mind that has done the job. imagine(belief, program): brain.py's Imagination. programs: [(program, belief, what came of it)]. wish: or what it should learn, on the desks of these.
    Returns the source of what is worth keeping, what it is made of and how often it has worked: (code, good, many), or None."""
    if not wish and not written(programs) and all(came.startswith("worked") and "reach(" not in program and "jaws(" not in program for program, _, came in programs):
        return None  # it has got by with the moves that it has
    own = "\n".join(source for source in sources.values() if "gives:" in source)
    told = f"{written(programs)}\n\n".lstrip() + "\n".join(f"{i}. {program}\n   The desk then: " + "; ".join(f"{n}: {t['name']}, {'stands' if t.get('stands') else 'open' if t.get('open') else 'lies'} at ({t['x']:.0f}, {t['y']:.0f})" for n, t in belief["things"].items())
                     + (f". In the jaws: {belief['held'][0]['name']}" if belief["held"] else "") for i, (program, belief, *_) in enumerate(programs))
    ideas = pushed = 0

    def answer(text, pictures=()):
        """What the mind answers once it has imagined all that it wants to know before."""
        nonlocal ideas
        said = answer_in(ask(text, pictures)) or {}
        while not said.get("code") and ideas < IDEAS and (tries := [t for t in said.get("imagine") or [] if isinstance(t, list) and len(t) == 2 and t[0] in range(len(programs))][:6]):
            ideas += 1
            with ThreadPoolExecutor(3) as pool:
                came = [*pool.map(lambda t: imagine(programs[t[0]][1], t[1]), tries)]
            note(f"has imagined {len(tries)} ways")
            said = answer_in(ask(DREAMT.format("\n\n".join(f"{k + 1}. {in_words(one)}" for k, one in enumerate(came))), [types.SimpleNamespace(mime_type="image/jpeg", data=one["sheet"]) for one in came if one.get("sheet")])) or {}
        return said
    said, best = answer((WISH if wish else WRITE).format(told=told, many=DESKS, wish=wish, own=own and OWN.format(own)) + FIRST), None
    better = 0
    for again in range(2 * ROUNDS):
        if again >= ROUNDS and again > better + 2:
            break
        code, at, done = said.get("code") or "", said.get("from"), not wish and said.get("proved", True)
        if not code:
            if not again or pushed:  # there was nothing to learn, or it has looked for other ways already
                break
            pushed, said = True, answer(OTHER)
            continue
        try:
            name, (needs, gives) = (skill := ast.parse(code).body[-1]).name, promises(ast.get_docstring(skill))
            beliefs = [programs[k][1] for k in (at if isinstance(at, list) else [at])]
            if not needs or not gives or not beliefs or any(belief["held"] for belief in beliefs) or name not in said["call"]:
                raise ValueError("it needs a docstring with needs: and gives:, a desk with empty jaws, and a call of it")
        except Exception as no:
            said = answer(f"That can't be tried: {no!r}. The same line of JSON again, put right.")
            continue
        began, seen = time.time(), practise(imagine, code, said["call"], beliefs, DESKS // 4, 100 * again)
        if any(r["ok"] for r in seen):  # else it is told of these at once
            seen += practise(imagine, code, said["call"], beliefs, DESKS - len(seen), 100 * again + len(seen))
        met, good = [r for r in seen if r["ok"] is not None], sum(bool(r["ok"]) for r in seen)
        note(f"{name}: {good} of {len(met)} imagined desks, and not for {len(seen) - len(met)}, in {time.time() - began:.0f} s")
        idle = sum(r["idle"] for r in seen)
        fits = len(met) >= DESKS / 2 and good >= GOOD * len(met) and not idle
        if len(met) >= DESKS / 2 and not idle and (best is None or good / len(met) > best[1] / best[2]):
            best, better = (code, good, len(met)), again
        if fits:
            break
        bad = sorted((r for r in seen if r["ok"] is False and r.get("sheet")), key=lambda r: r["story"][-1:])[::max(1, (len(met) - good) // 3)][:3]
        said = answer(CAME.format(name=name, many=len(seen), good=good, why=f" But on {idle} what it gives was so already before it began, so that says nothing: give something that only the move brings about." * bool(idle), least=round(GOOD * DESKS), table="\n".join(row(r) for r in seen),
                                         sheets="The sheets show, from the side, how it went on " + "; ".join(row(r)[:60] for r in bad) + "." if bad else ""),
                             [types.SimpleNamespace(mime_type="image/jpeg", data=r["sheet"]) for r in bad])
    if best and best[1] >= (DONE if done else GOOD) * best[2]:
        return best


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job")
    ap.add_argument("--port", type=int, default=8013, help="of the arm's server, which has the moves")
    args = ap.parse_args()
    job, began = json.loads(Path(args.job).read_text("utf-8")), time.time()

    def note(what, line):
        print(f"{time.time() - began:6.0f}  {what:5}  {line}", flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(at=round(time.time(), 2), t=round(time.time() - began, 1), what=what, line=line)) + "\n")

    async def news():
        """What has got into the notebook since that job began, like what the person has said about it."""
        lines = [line.split(". ", 1)[1] for line in (await arm.call_tool("learnt", dict(write=[], strike=[]))).content[0].text.splitlines()]
        heard.extend(new := [line for line in lines if line not in heard and line not in job["system"]])
        return "Since that job began this has got into your notebook:\n" + "\n".join(new) + "\n\n" if new else ""

    def ask(text, pictures):
        said = mind.ask(asyncio.run_coroutine_threadsafe(news(), loop).result() + text, pictures)
        print(f"{time.time() - began:6.0f}  said   {said}", flush=True)
        return said
    heard, loop, turn = [], asyncio.get_running_loop(), socket.socket()
    while True:
        try:
            turn.bind(("127.0.0.1", TURN))
            break
        except OSError:  # another job's turn
            await asyncio.sleep(2)
    mind, copies = Mind(job["system"]), Imagination(3)  # each takes 0.35 GB, and the arm may be at the next job
    try:
        async with Client(f"http://127.0.0.1:{args.port}/mcp", read_timeout_seconds=600) as arm:
            if job.get("story"):
                await asyncio.to_thread(ask, "This is a job that you have just done, in words:\n" + job["story"] + "\n\nIt is over. Answer just OK.", ())
            for what, way in dict(mend=mend, grow=lambda *a: learn(*a, wish=job.get("wish", ""))).items():
                sources = json.loads((await arm.call_tool("sources", {})).content[0].text)
                if move := await asyncio.to_thread(way, ask, lambda belief, program: copies.run(belief, program).result(), job["programs"], sources, lambda line: note(what, line)):
                    code = await asyncio.to_thread(with_card, ask, move[0]) if what == "grow" else move[0]
                    await arm.call_tool("practised", dict(code=code, worked=move[1], desks=move[2]))
                    note(what, f"{ast.parse(move[0]).body[-1].name}() is in use from now on")
    finally:
        copies.end()
        mind.end()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
