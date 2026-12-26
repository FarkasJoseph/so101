"""Has a skill, a function in moves/, practise at random simulated desks. Opus reads what went wrong and mends it, and a version that does better at desks that
neither has seen takes its place. The one before stays as .before. No arm, no graphics card, and it uses your Claude Code login.

    uv run agent/practice.py swap 'swap("cup", "pen")' "Swap the cup and the pen" --things "cup,pen"
    uv run agent/practice.py stand_up 'stand_up("domino")' "Stand one of the dominoes up on its end" --things "domino:4,sticky note" --rounds 5 --desks 20

A skill with parameters learns just what it is called with, so give it more calls: --also 'CALL' "ORDER", as often as you like. The desks take turns.
"""
import argparse
import ast
import contextlib
import ctypes
import itertools
import json
import os
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

from pretend import HERE, trial
from server import HAND, NAMES, RUN, save, store

AT_ONCE = 4  # simulators. Each takes 1 GB
SIZE = 60, 22, 14  # mm: of a thing that things.json doesn't know
FIRST = time.time_ns() // 10 ** 9  # the number of the first desk: other ones each time

MEND = f"""You mend a skill of a small robot arm: a Python function that programs call by name. You get its source, and what happened when it ran at random desks in a simulator. Find the causes, the ones behind most failures first, and mend those in general, for things of any shape that lie anywhere in reach: nothing about these particular desks, and no loops that try again around a fault that you could remove. It mustn't say that it is done when it isn't. Somebody stands there and waits, so it should also be quick: no look, no move and no check that isn't needed. Keep what works, its name, its parameters and what it returns. The code stays short and plain. After that you hear how your version did beside the one before, at new desks, and can try again. This is what it can call:

{RUN}

{NAMES}
{HAND}

MOVES

Answer with one or two sentences that name the causes, and then the whole function in one ```python block: only that one function, with its imports in it and one line that says what it does."""

JUDGE = """Somebody gives a robot arm an order, at a desk in a simulator. Write the test of whether the desk is right afterwards: def right(before, after), in Python, True or False. before and after are {name: dict(shape=, size=[long, wide, high], at=[x, y, z], rises=[long, wide, high], turn=)}, in mm and deg. shape: box, rod (round along its long side), disc, or pad, which is flat and stays put. size: its three sides, as it lay at first. at: where its middle is, x ahead of the arm, y to the arm's left, z over the desk, so half its height for what lies on the desk itself. rises: how steeply each of those sides points, 0 is level and 90 upright: [0, 0, 90] lies as it did at first, and [90, 0, 0] stands on its end. A rod may roll, so go only by its long side. turn: the direction of its long side from x towards y, 0 to 180. Test what the order means, and nothing about how it is done, with the tolerance that a person would have. Sizes are other ones at each desk. np is there, and the plain built-in functions, but nothing can be imported. Answer with only a ```python block."""


def kinds(text):
    """[(name, size, how many)] of "domino:4,sticky note"."""
    file = HERE / "things.json"
    met = json.loads(file.read_text("utf-8")) if file.exists() else {}
    parts = [part.strip().partition(":") for part in text.split(",")]
    return [(name, tuple(met.get(name, {}).get("size") or SIZE), int(n or 1)) for name, _, n in parts]


def good(seen):
    return sum(r["done"] and r["right"] for r in seen)


def false(seen):
    return sum(r["done"] and not r["right"] for r in seen)


def slow(seen):
    """How long the arm takes, s."""
    return sum(r["arm"] for r in seen) / len(seen)


def better(new, old):
    """Is it right more often, or as often with fewer false claims, or the same in a tenth less time? Both at the same desks."""
    a, b = (good(new), -false(new)), (good(old), -false(old))
    return a > b or a == b and slow(new) < .9 * slow(old)


def tell(seen):
    return f"{good(seen)} of {len(seen)}, and {false(seen)} times it said done and wasn't, in {slow(seen):.0f} s of the arm's time"


def block(answer):
    return (re.findall(r"```python\n(.*?)```", answer, re.S) or [""])[-1].strip()


def is_skill(code, name):
    with contextlib.suppress(SyntaxError):
        body = ast.parse(code).body
        return len(body) == 1 and isinstance(body[0], ast.FunctionDef) and body[0].name == name and bool(ast.get_docstring(body[0]))
    return False


def failures(seen):
    """The latest ones, for Opus, and the slowest of those that went well."""
    slowest = max([r for r in seen if r["done"] and r["right"]], key=lambda r: r["arm"], default=None)
    return "\n\n".join(f"Called as {r['call']}\nBefore: {r['before']}\nAfter: {r['after']}\nIt {'took that for done' if r['done'] else 'failed, by its own account'} after {r['arm']} s, and the desk is "
                       f"{'right' if r['right'] else 'not right'}. It said:\n{r['said']}" for r in [r for r in seen if not (r["done"] and r["right"])][-6:] + [slowest] * bool(slowest))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skill", help="its name in moves/")
    ap.add_argument("call", help="how to call it")
    ap.add_argument("order", help="what that is to bring about, in plain words. Success is judged by this")
    ap.add_argument("--things", required=True, help='what lies on the desk: "domino:4,sticky note"')
    ap.add_argument("--also", nargs=2, action="append", default=[], metavar=("CALL", "ORDER"), help="another way to call it")
    ap.add_argument("--rounds", type=int, default=3, help="how often Opus may mend it")
    ap.add_argument("--desks", type=int, default=12, help="in each round")
    ap.add_argument("--same", action="store_true", help="things of the same size at each desk. Without this they vary")
    args = ap.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal, and so are the simulators
    from quick import Half
    file, things = HERE / "moves" / f"{args.skill}.py", kinds(args.things)
    first = best = file.read_text("utf-8").strip()
    began, desks = time.time(), itertools.count(FIRST)

    def say(*what):
        print(f"{time.time() - began:4.0f} s ", *what, flush=True)

    judging = Half("opus", JUDGE)
    calls = []
    for call, order in [(args.call, args.order), *args.also]:
        judge = block(judging.ask(f"The order: {order}\nThe things, as (name, usual size, how many; more than one are called name 1, name 2 and so on): {things}"))
        calls.append((call, judge))
        say(f"After {call} a desk counts as right by this:\n\n{judge}\n")
    judging.p.terminate()
    moves = [ast.parse(other.read_text("utf-8")).body[0] for other in file.parent.glob("*.py") if other != file]
    others = "\n".join(f"{f.name}({ast.unparse(f.args)}): {ast.get_docstring(f)}" for f in moves)
    opus = None
    with ProcessPoolExecutor(AT_ONCE) as pool:
        def at_new_desks(*sources):
            """What came of each of them, all at the same new desks."""
            numbers = [next(desks) for _ in range(args.desks)]
            came = [*pool.map(trial, [(source, *calls[i % len(calls)], things, not args.same, n) for source in sources for i, n in enumerate(numbers)])]
            return [came[i:i + args.desks] for i in range(0, len(came), args.desks)]

        seen, = at_new_desks(first)
        say("as it is:", tell(seen))
        news = ""
        for i in range(args.rounds):
            opus = opus or Half("opus", MEND.replace("MOVES", others), "--effort", "medium")
            answer = opus.ask(f"{news}The order: {args.order}. Called as {' or '.join(call for call, _ in calls)}. The best version so far worked at {tell(seen)}:\n\n```python\n{best}\n```\n\nWhere it failed last:\n\n{failures(seen)}")
            say("Opus:", answer.split("```")[0].strip())
            if not is_skill(new := block(answer), args.skill):
                news = "Your last answer had no single function of that name with a line that says what it does.\n\n"
                continue
            old_came, new_came = at_new_desks(best, new)
            say(f"version {i + 1}: {tell(new_came)}. The best one before, at the same desks: {tell(old_came)}")
            if better(new_came, old_came):
                best, seen, news = new, new_came, "Your last version did better, and is the best one now.\n\n"
            else:
                seen += old_came
                news = f"Your last version was no better: {tell(new_came)}, and the one before {tell(old_came)} at the same desks. So go on from that one. What came of yours:\n\n{failures(new_came)}\n\n"
        if opus:
            opus.p.terminate()
        if best != first:
            seen, new_came = at_new_desks(first, best)
            say(f"at the last new desks: {tell(new_came)}. The one it began with: {tell(seen)}")
            if better(new_came, seen):
                store(file, best)
                seen = new_came
                say(f"{file.name} is the new version now, and the old one is {file.stem}.before")
            else:
                say("not better there, so it stays as it was")
    counts = HERE / "practised.json"
    known = json.loads(counts.read_text("utf-8")) if counts.exists() else {}
    known[args.skill] = dict(worked=good(seen), desks=len(seen), date=time.strftime("%Y-%m-%d"), source=zlib.crc32(file.read_text("utf-8").encode()))
    save(counts, known)
    say(f"{args.skill} worked at {good(seen)} of {len(seen)} desks")


if __name__ == "__main__":
    main()
