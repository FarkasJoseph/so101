"""What the arm has worked out by itself becomes a move of its own. After a job Opus writes it down so that it does for other things too, and the arm practises that in its imagination, on
desks with other sizes, places and weights. Opus sees what went wrong there and mends it. What works often enough is kept in moves/, and offered like any other move from then on.

    uv run --project vla agent/learn.py job.json      the same for a job from a file: {story, programs: [[program, belief], ...], moves, notes}, or for a wish: {wish, programs, moves, notes}

Such a move says in its docstring what has to be so before and what is so afterwards, as Python:

    def turn_over(n):
        '''Turns number n upside down in the jaws and leaves it standing.
        needs: t["stands"] and 55 < t["long"] < 125
        gives: t["stands"] and t["top"] != was["top"]'''

So it is known what it is good for before it is tried, and whether it has worked once it is over: see so().
"""
import ast
import copy
import json
import re
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from record import Known

HERE = Path(__file__).parent
DESKS = 24  # imagined ones for each try of a move
GOOD = .75  # of them where it has to work, to be kept
DONE = .35  # the same for what the arm has done already: the copy knows what can be reached, but is often wrong about what holds
ROUNDS = 6  # so often it is written, at most
SIZES = .5, 1.5  # times as large as what it was made for
RULES = """- It works for every thing for which that can work, wherever it is and however large. So it takes places and sizes from numbered(n) and from what the hand feels, and works out heights and openings from them. No number from today's desk stands in it. What has proved itself on the arm stays: the order of things, how the hand gets away, how much room it leaves.
- What your moves do already it leaves to them.
- Into it goes what you had to find out by trying, like how the thing has to be held, how high and how fast. What a person decides is an argument, with today's way as its default: with which thing, where, along which path, which way round, how often. Rather one argument that allows anything, like a list of points, than several that only allow today's pattern.
- numbered(n) is a dict: name; x, y, of its middle; long, wide, high, in mm, as it lies or stands (long is its height if it stands); stands and open, True if it does or is; turn, in deg, for what lies: the way from its foot to its top end; top, only for what stands: "up" or "down". A thing's two ends can only be told apart by turn and top.
- If things aren't as it needs them it raises RuntimeError with the reason, before it takes anything. It returns the number that the thing has in the list afterwards.
- Its docstring says in at most 40 words what it does, for somebody who has never seen it. Then come two lines, each with one Python expression:
needs: what has to be so before
gives: what is so afterwards if it has worked
They know its arguments by name; t, the thing that the first argument is the number of, as a dict like numbered(n); things, the whole list by number; held, whether the jaws hold t. gives also knows was and before, which are t and things as they were. What the list doesn't say is None there. gives must not be so already before the move, or nobody can tell whether it has done anything.

It will be tried on {many} imagined desks with things of other shapes, from half to one and a half times the size, at other places, heavier, lighter, smoother and rougher, and with a list that is some mm wrong. Then you hear what came of that."""
WRITE = """The job is over. Maybe you have worked something out in it that the arm should have as a move of its own from now on. These are the programs that you wrote yourself, each with what lay on the desk when it began:
{told}

If one of them, or several in a row, have done something on the arm that none of your moves does, write that down as one function, so that you have it at once another day. What took you several tries counts most. Make it do that for other things and at other places too.{own}
""" + RULES + """
Answer with one line of JSON and nothing else: {{"code": "def ...", "from": 3, "call": "turn_over(2)"}}
from: which of the programs above began with the desk as this move needs it. The jaws have to be empty there. call: what would have done the job from there: moves that bring the thing to where the new one can begin, if it takes any, and then the new one.
Only if your moves do all of that already, {{"code": ""}}."""
OWN = """ If one of these, which you have worked out on other days, does nearly that, write that one anew under its name instead, so that it does both. Its old calls must still work.
{}"""
WISH = """Nobody wants anything right now, so there is time to learn a move that you don't have yet. It should do this: {wish}

These are the desks to try it on:
{told}

Write it as one function. Think about what the hand can reach, and what else could be touched on the way.
""" + RULES + """
Answer with one line of JSON and nothing else: {{"code": "def ...", "from": 0, "call": "turn_over(2)"}}
from: which of these desks it is for. The jaws are empty there. call: what does it there: other moves first, if it takes any to bring the thing to where the new one can begin, and then the new one."""
CAME = """{name}() has been tried on {many} imagined desks. It did what it gives on {good} of them.{why}
{table}
{sheets}
Mend what fails most often, at its cause. If it can't work for some things, let needs say so, but no tighter than that. Before it is kept it has to work on {least} of {many}, and its needs have to be met on at least half of the desks. Answer with the same line of JSON as before, with the whole function."""


def promises(doc):
    """What such a docstring says has to be so before, and is so afterwards. None: it doesn't say."""
    return [found and found[1].strip() for found in (re.search(rf"^\s*{word}:(.+)$", doc or "", re.M) for word in ("needs", "gives"))]


def so(words, given, now, before, came=None):
    """Is that so? given: the move's arguments by name. now, before: the things by number, and what the jaws hold as "held". came: what the move has returned."""
    first = next(iter(given.values()), None)
    pick = lambda things, *numbers: Known(next((things[n] for n in numbers if type(n) is int and n in things), things.get("held") or {}))
    t = pick(now, came, first)
    things, was = [{n: Known(o) for n, o in list_.items() if n != "held"} for list_ in (now, before)]
    try:
        return bool(eval(words, dict(np=np), given | dict(t=t, was=pick(before, first), things=things, before=was, held=bool(now.get("held")) and t == now["held"])))
    except Exception:
        return False


def moves(folder, counts=lambda file: "", which="*"):
    """All such moves, as brain.py tells them to the mind. counts: what is known of how often one has worked."""
    out = []
    for f in sorted(folder.glob(f"{which}.py")):
        skill = ast.parse(f.read_text("utf-8")).body[0]
        doc = ast.get_docstring(skill) if isinstance(skill, ast.FunctionDef) else None
        if promises(doc)[1]:
            out.append(f"{skill.name}({ast.unparse(skill.args)}): {' '.join(doc.split())} {counts(f)}".strip())
    return "\n".join(out)


def varied(belief, n, rng):
    """That desk, but with a larger or smaller thing for number n, all of it a bit elsewhere, and what the list says some mm wrong."""
    state = copy.deepcopy(belief)
    for k, t in state["things"].items():
        a, r = np.arctan2(t["y"], t["x"]), np.hypot(t["x"], t["y"])
        if str(k) == str(n):
            a, r = a + np.radians(rng.uniform(-20, 20)), np.clip(r + rng.uniform(-30, 30), 150, 310)
            long, wide = np.exp(rng.uniform(*np.log(SIZES), 2))
            deep = wide if abs(t["wide"] - t["high"]) < 3 else np.exp(rng.uniform(*np.log(SIZES)))
            kind = rng.choice(["as it was", "round", "square"])  # one that has the same shape, a rod, or a box
            made = t.get("parts") or [("square", t["wide"], t["high"], t["long"])]
            t.update(long=t["long"] * long, wide=t["wide"] * wide, high=t["high"] * deep)
            if kind != "as it was":
                t["high"] = min(t["wide"], t["wide"] * rng.uniform(.4, 1.2)) if kind == "square" else t["wide"]
            t["parts"] = [(k, across * wide, high * deep, tall * long) for k, across, high, tall in made] if kind == "as it was" else [(kind, t["wide"], t["high"], t["long"])]
            t.pop("size", None)
            if not t.get("stands"):
                t["turn"] += rng.uniform(-40, 40)
        else:
            a, r = a + np.radians(rng.uniform(-5, 5)), r + rng.uniform(-15, 15)
        t.update(x=float(r * np.cos(a)), y=float(r * np.sin(a)))
    return state | dict(off={k: rng.normal(0, 2.5, 3).tolist() for k in state["things"]}, smooth=float(rng.uniform(.6, 1.3)), heavy=float(rng.uniform(.6, 1.8)))


def practise(imagine, code, call, belief, many, first=0, wanted=lambda: False, at_once=3):
    """[{ok, state, ...what the imagination says}] for as many desks. ok: whether the move did what it gives, None if it wasn't for that desk, or never began."""
    name, n = ast.parse(code).body[-1].name, None
    for node in ast.walk(ast.parse(call)):  # the thing that it is about
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == name and node.args and isinstance(node.args[0], ast.Constant):
            n = node.args[0].value

    def one(seed):
        state = varied(belief, n, np.random.default_rng(seed))
        came = {} if wanted() else imagine(state | dict(skill={name: code}), call)
        tries = [(went, idle) for what, went, idle in came.get("trials", []) if what == name]
        return came | dict(ok=tries[-1][0] if tries else None, idle=bool(tries) and tries[-1][1], state=state, n=n)
    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(one, range(first, first + many)))


def row(r):
    """One desk of those, in a line."""
    t = r["state"]["things"].get(str(r["n"])) or r["state"]["things"].get(r["n"]) or {}
    what = f"{t.get('long', 0):.0f} x {t.get('wide', 0):.0f} x {t.get('high', 0):.0f} mm at ({t.get('x', 0):.0f}, {t.get('y', 0):.0f})"
    if r["ok"]:
        return f"{what}: worked"
    said = [line for line in (r.get("said") or r.get("error") or "").splitlines() if line.strip()]
    return f"{what}: {'not for that' if r['ok'] is None else 'FAILED'}. {' | '.join(said[-2:])[:260]}" + (f" | {' | '.join(r['story'][-3:])}"[:300] if r.get("story") and r["ok"] is False else "")


def learn(ask, imagine, programs, note=print, wanted=lambda: False, wish="", own=""):
    """ask(text, pictures): the mind that has done the job. imagine(belief, program): brain.py's Imagination. programs: [(program, belief)], those of its own. wish: or what it should learn, on the desks of these. wanted: whether somebody wants
    something else by now. Returns the source of what is worth keeping, what it is made of and how often it has worked: (code, good, many), or None."""
    from brain import answer_in
    told = "\n".join(f"{i}. {program}\n   The desk then: " + "; ".join(f"{n}: {t['name']}, {'stands' if t.get('stands') else 'open' if t.get('open') else 'lies'} at ({t['x']:.0f}, {t['y']:.0f})" for n, t in belief["things"].items())
                     + (f". In the jaws: {belief['held'][0]['name']}" if belief["held"] else "") for i, (program, belief) in enumerate(programs))
    said, best = answer_in(ask((WISH if wish else WRITE).format(told=told, many=DESKS, wish=wish, own=own and OWN.format(own)), ())) or {}, None
    for again in range(ROUNDS):
        code, k = said.get("code") or "", said.get("from")
        if not code or wanted():
            break
        try:
            name, (needs, gives) = (skill := ast.parse(code).body[-1]).name, promises(ast.get_docstring(skill))
            belief = programs[k][1]
            if not needs or not gives or belief["held"] or name not in said["call"]:
                raise ValueError("it needs a docstring with needs: and gives:, a desk with empty jaws, and a call of it")
        except Exception as no:
            said = answer_in(ask(f"That can't be tried: {no!r}. The same line of JSON again, put right.", ())) or {}
            continue
        began, seen = time.time(), practise(imagine, code, said["call"], belief, DESKS // 4, 100 * again, wanted)
        if any(r["ok"] for r in seen):  # else it is told of these at once
            seen += practise(imagine, code, said["call"], belief, DESKS - len(seen), 100 * again + len(seen), wanted)
        met, good = [r for r in seen if r["ok"] is not None], sum(bool(r["ok"]) for r in seen)
        note(f"{name}: {good} of {len(met)} imagined desks, and not for {len(seen) - len(met)}, in {time.time() - began:.0f} s")
        idle = sum(r["idle"] for r in seen)
        fits = len(met) >= DESKS / 2 and good >= GOOD * len(met) and not idle
        if len(met) >= DESKS / 2 and not idle and (best is None or good / len(met) > best[1] / best[2]):
            best = code, good, len(met)
        if fits:
            break
        bad = sorted((r for r in seen if r["ok"] is False and r.get("sheet")), key=lambda r: r["story"][-1:])[::max(1, (len(met) - good) // 3)][:3]
        said = answer_in(ask(CAME.format(name=name, many=len(seen), good=good, why=f" But on {idle} what it gives was so already before it began, so that says nothing: give something that only the move brings about." * bool(idle), least=round(GOOD * DESKS), table="\n".join(row(r) for r in seen),
                                         sheets="The sheets show, from the side, how it went on " + "; ".join(row(r)[:60] for r in bad) + "." if bad else ""),
                             [types.SimpleNamespace(mime_type="image/jpeg", data=r["sheet"]) for r in bad])) or {}
    if best and best[1] >= (GOOD if wish else DONE) * best[2]:
        return best


if __name__ == "__main__":
    from brain import BRAIN, Imagination, Mind
    job = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    mind, copies = Mind(BRAIN.replace("MOVES", job["moves"]).replace("KNOWN", "").replace("NOTEBOOK", job.get("notes", ""))), Imagination()

    def ask(text, pictures):
        said = mind.ask(text, pictures)
        print(said, flush=True)
        return said
    try:
        if job.get("story"):
            ask("This is the story of the job, in words:\n" + job["story"] + "\n\nAnswer just OK.", ())
        print(learn(ask, copies.run, job["programs"], lambda line: print(line, flush=True), wish=job.get("wish", "")))
    finally:
        copies.end()
        mind.end()
