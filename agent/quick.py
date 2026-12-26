"""Say what you want, and the arm does it as quickly as it can. There are three layers, and each wakes the next one only where it is at its end:

    0  code    finds things by their names, plans, moves, checks that with the camera and tries again: server.py's move() and job()
    1  Haiku   turns a sentence into such moves, in about 0.6 s. It can't see, and says so when it would have to
    2  Opus    looks, thinks and writes a program for all the rest. What it works out it can keep as a new move, which layer 1 has from then on

    uv run --project vla agent/server.py --names     a simulated arm, or with --real and --camera yours. Its page has a box for this too
    uv run agent/quick.py                            or here, in a second terminal

It uses your Claude Code login, for both of them.
"""
import argparse
import ast
import asyncio
import base64
import contextlib
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import httpx2
from mcp.client import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

LOOK, LATER, CHANGES = "LOOK", "LATER", "That changes what it is doing now."
LOG = Path(__file__).parent / "logs" / "orders.jsonl"  # for whoever wants to know later what was asked, and what came of it
STOP = re.compile(r"\W*((please|no|wait)\W+)*((stop|halt|freeze)\b.*|(wait|no|don't)(\W+(stop|halt|wait|no|don't|it|that|now|please))*\W*)", re.I | re.S)  # that has no time for Haiku
QUICK = f"""You are Haiku, the quick half of a robot arm at a desk. You turn what a person says into a short Python program for it, and answer with nothing but that program. You can't see the desk. There are these moves:

move("red pen", "far left of", "blue cup")   takes the first thing and puts it down there
give("red pen")                              hands it to the person
practice("red pen")                          tries out how to handle it, when they ask for that
back()                                       undoes what the arm did last, whatever that was: for "undo that", "put it back", "no, that was wrong"
back("red pen")                              puts a thing that they name back where it lay before it was last moved. Not for "back into the cup" or "turn it back"
back(minutes=10)                             puts everything back where it lay then, and back("everything") where it lay before they began
stow()                                       folds the arm up until the next order: for "fold up", "go to sleep", "we're done"
moved("red pen")                             answers who moved it last, at what time, and where it lay before. moved() answers what has been moved so far

When several things have to be moved, put all of that into one job. "every key" is all the keys there are:

job(("red pen", "far left of", "blue cup"), ("every key", "on", "tray"))

Only if the person says that it has to stay so, or happen whenever they put something down, a job can go on watching. For 10 minutes, if they don't say how long. The arm does nothing else all that time, so this comes last, after what they want now:

give("red pen")
job(("every key", "on", "tray"), keep=10)

Where it goes is "on", "next to", "away from", "left of", "right of", "in front of" or "behind". With "far " before the last four it goes at least 13 cm away. A camera finds the things by the words you give it: use the person's own, with a colour if they said one, but without "the" or "my". Left and right are the arm's own, and the person means that too. You may be told of more moves that it has learnt. Use them just like that one. Each of them looks at the desk by itself and finds its things and a free place, so never wake Opus only because you don't know where something lies. And one of them often does several steps of an order: read what it says it does, and leave out whatever it does anyway. If it had learnt coin_tower(name): "Stacks all of that name into a tower and knocks it over", then "empty the box, stack the coins up, topple them, and put the pen on the tray" would be

empty_box()
coin_tower("coin")
move("pen", "on", "tray")

You may also be told the names of things that it has met. It takes anything else just as well.

Opus, the other half, is slow, but it can see and think. Answer only {LOOK} to wake it, if the person wants anything that isn't made of such moves, or if it takes a look at the desk to know which thing or place they mean, like "the biggest one", "here" or "in front of me". A thing that you have never heard of is no reason for that: give the move with their words for it, and the camera looks. Never make do with a move that is only something like it, or with a part of the order: if any of it is for Opus, then all of it is. After {LOOK} comes a colon and why, in a few plain words, since the person reads them: "{LOOK}: I can't see which one is the biggest".

If somebody stopped the arm and now says to go on, give the program that was running once more.

People move things without your hearing of it. So when they ask for what was done before, do it again, or wake Opus again if it took Opus: you can't know that it is so already, and they look for themselves.

What the person says while a program of yours still runs has (Meanwhile) in front. If it changes what the arm is at, or if that program goes on for minutes, answer with the whole program as it should be from now on: first what is new, then one job with everything else that has to be so, done or not, and with its keep=10 if it had that. For example, when they want a pen while job(("cup", "on", "tray"), keep=10) runs:

give("pen")
job(("cup", "on", "tray"), keep=10)

If it should just end, answer job(), with nothing in it. If what they say has time until the arm is done, answer only {LATER}.

You are told how each program of yours ended. If the camera didn't know a thing by its name, you hear what else lies there. If one of the names there is just another word for what they want, go on with that name, from that line of the program. Otherwise try one other everyday word for the very same thing, like "tape" for "sellotape", but only once, and never a word for another thing. After any other failure answer {LOOK}."""
SLOW = """You are Opus, the slow half of a robot arm at a desk, the one that can see and think. Haiku, the quick half, gets every order first, and only passes on what it couldn't do, with what it has tried and with what look() shows now. Do what the person asked: they stand there and wait.

Use the tool mcp__arm__run_by_name, with move() where that will do. For the rest, find out on the real thing how it has to be done: write a function out of what that tool has, try it, look at what happened, and change it. Use snap() in the middle of a move to see how it is going. Go around things and leave room: once the arm has run into something, it waits for a person. Otherwise do without their help: if something goes wrong or is in the way, find another way, clear it aside, or put things back and start over. Ask them only for what has left the arm's reach or is broken, and don't wait for that: they may be away, so do all that you can without it.

First do what they asked, by what you see: tell move() with at= which one they mean, and write nothing that finds that out. What the desk's picture doesn't show, the wrist's camera may: reach(230, 0, 130), snap(wrist=True) and print(outlines(name, wrist=True)). move() takes a thing there too, if about() has told it its size. move() and job() look by themselves whether it lies there in the end. What it is you knew before, so don't check that once more.

They wait for every line that you write, so write little. What a program defines, imports and works out is still there in all your next ones, also its numbers and lists: never write a function out twice. To mend one, change(f, "a piece of it", "what is to stand there instead"), and call it. That goes for the moves that it knows too: print(code(f)) shows how one is made, and change() and keep() make it better for good. Reuse and mend them before you write your own.

Haiku is blind, and learns from you. But answer the person first, as soon as they have what they asked for: keep nothing before that. You are asked right after it what Haiku is to have from it, when nobody waits any more:
- For what may be asked for again, a function whose parameters are names of things, with one line that says what it does. Haiku picks it by that line alone, so say in everyday words all that it does from start to end, and that it finds things by itself. It gets all places, sizes and angles when it runs, from outline() and find(), and none from your pictures. At its end it looks whether that worked, and raises an error in plain words if it didn't: move() and job() do that themselves. Once a picture shows that it worked, keep() it. That can be in a program that only defines it.
- For a thing that was new or gave you trouble, about(): its sides, and what one has to mind with it.

For example:

def gather(a, b, goal):
    "Puts two things next to a third."
    move(a, "next to", goal)
    move(b, "next to", goal)
gather("pen", "ruler", "cup")

Use the run tool, and pixels, only where that can't work.

The person reads all that you say, as it is, so no Markdown. They read it on the arm's page, right beside its picture, its buttons and the box that they type in, and see there what your programs print, so print words: the gray bar is 143 mm long. Left and right are the arm's own, for the person too, as in move(): the arm's left is on the right of the picture. So say "the arm's left, so right in the picture", never only "left". Before each program say what you do now, in one sentence of at most 15 plain words, like "Two of four stand, now the third." If there are several to do, say how far you are. At the end begin with Done: or Not done: and say in one sentence what came of it or what is missing, at most 25 words. If the person has to do something now, say that last, in a sentence that begins with "Please". For Go on the page asks them by itself."""


WATCH = f"""You watch over a robot arm at a desk. Haiku, which can't see, turns what a person says into a program, and the arm is at that already when you get to read it. Nobody waits for you, and you move nothing: you only see to it that a wrong plan ends early.

Will the plan do all that the person asked for, in that order, with the right things, and with nothing that they wouldn't want? Each move looks at the desk by itself, finds the things by their names and a free place for them, tries again if it slips, and says so if it fails. So where things lie, what is hidden, and whether a grip will hold are none of your business, and neither is what the person did before.

If the plan is right, or if you aren't sure, answer only OK. If something that the person asked for surely won't come of it, answer WRONG, a colon, and in one short sentence that the person can understand what is missing or wrong. The plan then ends after what the arm is at, and Opus takes over with what you said.

These are the moves:

{QUICK[QUICK.index('move("red pen"'):QUICK.index(" You may be told of more")]}"""
LEARN = """(The person has your answer now, and nobody waits. What is Haiku to have from that? keep() the move if a picture showed that it worked, and about() what was new or gave you trouble, all in one program that moves nothing. If there is nothing worth it, run none. Then answer in one short line what you have kept.)"""
PLACES = "x y z x2 y2 z2 c d g n r at to img rim path side turn deg roll heading close away thing corners places lines".split()  # what a move calls these


class Gone(Exception):
    """Claude can't answer."""


class Half:
    """A Claude that stays open, so that it answers at once and remembers what was said."""

    def __init__(self, model, system, *tools):
        if not shutil.which("claude"):
            raise Gone("Claude Code isn't installed")
        self.p = subprocess.Popen([shutil.which("claude"), "-p", "--model", model, "--effort", "low", "--system-prompt", system, "--tools", "", *tools, "--strict-mcp-config", "--setting-sources", "",
                                   "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", cwd=tempfile.gettempdir())
        self.layer, self.news, self.lock = dict(haiku=1, opus=2)[model], [], threading.Lock()  # news: what has happened since it was last asked

    def ask(self, text, tell=lambda *_, **__: None, desk=()):
        """tell: do()'s. It hears what this one gets, and from Opus also what it thinks and says, and each program that it runs by itself. desk: what look()
        gave, for it to see with that."""
        with self.lock:
            return self.answer(text, tell, desk)

    def answer(self, text, tell, desk):
        got = "\n\n".join([*self.news, *[c.text for c in desk if c.type == "text"], text])
        pictures = [dict(type="image", source=dict(type="base64", media_type=c.mime_type, data=c.data)) for c in desk if c.type == "image"]
        tell(self.layer, got=got, pictures=[base64.b64decode(p["source"]["data"]) for p in pictures])
        self.p.stdin.write(json.dumps(dict(type="user", message=dict(role="user", content=[*pictures, dict(type="text", text=got)]))) + "\n")
        self.p.stdin.flush()
        self.news, calls = [], 0  # how many programs of its haven't come back: it may call several at once
        for line in self.p.stdout:
            said = json.loads(line)
            if said["type"] == "result":
                if said["is_error"]:
                    raise Gone(said.get("result", "Claude couldn't answer"))
                return said["result"]
            for part in said["message"]["content"] if self.layer == 2 and said["type"] in ("assistant", "user") else []:
                if part["type"] == "tool_result":
                    came = [dict(type="text", text=part["content"])] if isinstance(part["content"], str) else part["content"]
                    pictures = [base64.b64decode(c["source"]["data"]) for c in came if c["type"] == "image"]
                    tell(0, "\n".join(c["text"] for c in came if c["type"] == "text"), pictures=pictures)
                    calls -= 1
                    if not calls:
                        tell(2)
                elif part["type"] == "tool_use":
                    calls += 1
                    tell(2, program=part["input"].get("program") or part["name"].split("__")[-1] + "()")
                    tell(0)
                elif words := part.get(part["type"], "").strip():  # its thinking, or its text
                    tell(2, words, thinks=part["type"] == "thinking")
                    tell(2)
        raise Gone("Claude has ended")


def program_in(text):
    """The program in an answer, without what it may have said around it. Empty if there is none. What goes on from now on comes last in it: that is a
    keep=10. One that has another time stays where the person said it."""
    lines = (re.findall(r"```(?:python)?\n(.*?)```", text, re.S) or [text])[-1].strip("`: \n").splitlines()
    for i in range(len(lines)):
        with contextlib.suppress(SyntaxError):
            steps = ast.parse(program := "\n".join(lines[i:]).strip()).body
            return "\n".join(sorted((ast.get_source_segment(program, step) for step in steps), key=lambda step: "keep=10)" in step))
    return ""


def resumed(program):
    """The same, for an arm that may still hold something, or have done a part of it: a job() sees to both."""
    program = re.sub(r"(?m)^move\((.*)\)$", r"job((\1))", program)
    return program if re.match(r"(job|take|give|back)\(", program) else "job()\n" + program


def over(said):
    """Is a program done, or is it up to a person now, by what came of it?"""
    return not re.search("The program ended there|ran into something", said) or bool(re.search("Somebody stopped|pressed Go on", said))


def split(program, said):
    """The step of a program that went wrong, by what came of it, and the steps after that. Only of one that is a list of moves: each stands for itself there."""
    steps = ast.parse(program).body
    line = re.findall(r"^Line (\d+).*(?:The program ended there|ran into something)", said, re.M)
    if line and all(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) for s in steps):
        for i, step in enumerate(steps):
            if step.lineno <= int(line[-1]) <= step.end_lineno:
                return ast.unparse(step), "\n".join(map(ast.unparse, steps[i + 1:]))
    return "", ""


def blindly(move):
    """Can somebody call that move who doesn't see the desk? Not if it has to be told where something lies, in numbers. move: how it is called, a colon, and what it does."""
    args = ast.parse(f"def {move[:move.index('): ') + 1]}: 0").body[0].args
    needs = [a.arg for a in args.args[:len(args.args) - len(args.defaults)] + [args.vararg] * bool(args.vararg)]
    return not any(a in PLACES or f"{a}=(x, y)" in move for a in needs)


async def knows(arm):
    """What Opus has found out, for Haiku."""
    said = (await arm.call_tool("look", {})).content[0].text
    met = ", ".join(re.findall("^It has met the (.*?):", said, re.M))
    return [f"(The arm also knows this move: {k})" for k in re.findall("^It knows (.*)", said, re.M) if blindly(k)] + [f"(Things that it has met, though it takes any other too: {met})"] * bool(met)


async def do(arm, quick, slow, watch, tell, now, order):
    """tell(layer, got=...) says that this one is at work from now on, and what it was given for that. tell(layer, text) or tell(layer, program=...) says what
    it came up with, tell(0) that the code runs that, and tell(0, text, pictures=...) what came back from it. now: see meanwhile()."""
    ask, tries, step, rest, redone = order, 0, "", "", []

    def once_more(said):
        """What to run again at once, before anybody has to think: moves look at the desk anew, and most fail by bad luck. Each step only once."""
        if not step or step in redone or over(said) or "still holds" in said:
            return ""
        redone.append(step)
        return f"{step}\n{rest}".strip()

    async def read(program):
        """What is wrong with Haiku's plan. Opus reads it while the arm is at it already, so a wrong one ends early and nobody has waited for a right one."""
        asked = order
        try:
            said = await asyncio.to_thread(watch.ask, f"The person said: {asked}\nThe arm is at this now:\n{program}")
        except Gone:
            return ""
        if not said.startswith("WRONG") or asked != order:  # they want something else by now
            return ""
        if now.runs:
            await arm.call_tool("enough", {})
        return said[len("WRONG:"):].strip()

    async def learn(said):
        """What Opus has found out, for Haiku. The person has their answer by then."""
        if said and not re.search("Somebody stopped", said):
            with contextlib.suppress(Gone):
                await asyncio.to_thread(slow.ask, LEARN, functools.partial(tell, learns=True))
        known = await knows(arm)
        quick.news += known
        watch.news += known

    if now.learns:  # what comes next may be for a move that Opus is only just keeping
        await now.learns
    if not re.match(r"\W*(done\W+)?go on\b", order, re.I):  # that is still the order that was stopped
        await arm.call_tool("order", dict(words=order))  # for the memory: what follows is all for that
    for again in range(3):
        answer = await asyncio.to_thread(quick.ask, ask, tell)
        program, why = program_in(answer), re.search(rf"\b{LOOK}\b[:\s]*(.*?)\.?$", answer, re.M)
        if why or again and not program:  # words are only an answer before it has tried anything
            break
        if not program:
            tell(1, answer)
            if not re.search(r"<|\w\(|#", answer):  # "You're welcome."
                return
            ask = f"That moves nothing. Answer with the program, or {LOOK} if you can't know what there is to do"  # now and then it writes a tool call, though it has no tools, or only a comment
            continue
        if program == "job()" and not now.held and not again:  # that ends what runs, and nothing does
            ask = "The arm isn't at anything, and you can't know that it is so already. Answer with the move that sees to it"
            continue
        reads = asyncio.create_task(read(program)) if not again and not now.held else None  # later ones may do only what is left
        while program:
            if now.held:
                program = resumed(program)
            tell(1, program=program)
            tell(0)
            now.runs, now.next, tries = program, "", tries + 1
            said = (await arm.call_tool("run_by_name", dict(program=program))).content[0].text
            now.runs, now.held = "", "Somebody stopped" in said or "still holds" in said or now.next
            slow.news.append(f"(The person asked: {order}\nHaiku ran:\n{program}\nand that ended with: {said})")
            tell(0, said)
            step, rest = split(program, said)
            program = "" if "Somebody stopped" in said else now.next
            if program:
                order = now.words
                await arm.call_tool("order", dict(words=order))
            else:
                program = once_more(said)
        wrong = reads and await reads
        if wrong and not re.search("Somebody stopped|pressed Go on", said):
            tell(2, f"That plan isn't right: {wrong}")
            slow.news.append(f"(You had read that plan while it ran, and found: {wrong})")
            step = rest = ""
            break
        ask = f"That ended with: {said}"
        if over(said):
            quick.news.append(f"({ask})")
            return
    tried = f", after {tries} tr{'y' if tries == 1 else 'ies'}" * bool(tries)
    tell(1, f"hands it over{tried}" + (f": {why[1]}" if why and why[1] else ""))
    while True:
        mend = f"""{order}

(Haiku has a plan for that, and it went well up to this step: {step}
See to that step only""" if step else order
        if rest:
            mend += f""", and to what has to be put right for the next ones. As soon as you have answered, these run without you:
{rest}
If they can't work any more, do all the rest yourself, and begin your answer with: I did all the rest."""
        mend += ")" * bool(step)
        said = await asyncio.to_thread(slow.ask, mend, tell, (await arm.call_tool("look", {})).content)
        if not rest or re.match(r"\W*(I did all the rest|Not done)\b", said):
            break
        program = rest
        while program:
            tell(1, program=program)
            tell(0)
            now.runs = program
            said = (await arm.call_tool("run_by_name", dict(program=program))).content[0].text
            now.runs, now.held = "", "Somebody stopped" in said or "still holds" in said
            tell(0, said)
            slow.news.append(f"(After that this ran:\n{program}\nand ended with: {said})")
            if over(said):
                quick.news.append(f"(Opus mended a step, and your plan went on. That ended with: {said})")
                now.learns = asyncio.create_task(learn(said))
                return
            step, rest = split(program, said)
            program = once_more(said)
    quick.news.append(f"(Opus took that over. It says: {said})")
    now.learns = asyncio.create_task(learn(said))


async def meanwhile(arm, quick, now, text, tell):
    """What somebody says while the arm is at an order. Returns LATER if it has time until that is done, CHANGES if the arm goes over to another program, or an
    answer. now: Haiku's program that runs, the one that is to follow it at once, the words for that, and whether the arm may still hold something."""
    if STOP.fullmatch(text):
        await arm.call_tool("stop", {})
        return "It has stopped."
    if not now.runs:
        return LATER
    answer = await asyncio.to_thread(quick.ask, f"(Meanwhile) {text}", tell)
    program = program_in(answer)
    if not now.runs or re.search(f"{LATER}|{LOOK}", answer):
        if LOOK in answer:  # that is for Opus, and not for in ten minutes
            await arm.call_tool("enough", dict(watching=True))
        return LATER
    if not program:
        return answer
    if ask := re.fullmatch(r'moved\((?:"(.*)")?\)', program):  # the arm can go on while it answers that
        return (await arm.call_tool("moved", dict(name=ask[1]))).content[0].text
    if resumed(program) == resumed(now.next or now.runs):  # "thanks"
        return "It is at that."
    now.next, now.words = program, text
    tell(1, program=program)
    await arm.call_tool("enough", {})
    return CHANGES


@contextlib.asynccontextmanager
async def layers(port, tell):
    """Gets all three ready. Gives three functions: one takes an order and sees to it, one stops the arm, and one takes what somebody says in the middle of an order.
    tell: see do()."""
    def told(layer, text="", program="", got="", learns=False, **more):
        if got or text or program:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), layer=layer, got=got, said=text, program=program)) + "\n")
        if not learns:  # that is about an order that is over
            tell(layer, text, program=program, got=got, **more)
    LOG.parent.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{port}/mcp"
    patient = create_mcp_http_client(timeout=httpx2.Timeout(30, read=None))  # a call that times out would stop the arm
    async with Client(streamable_http_client(url, http_client=patient)) as arm:
        quick = Half("haiku", QUICK)
        slow = Half("opus", SLOW, "--mcp-config", json.dumps(dict(mcpServers=dict(arm=dict(type="http", url=url, timeout=3600000)))), "--allowedTools", "mcp__arm",
                    "--thinking-display", "summarized")  # or its thoughts come empty. Claude's own SDK has it as `display`
        watch = Half("opus", WATCH)
        await asyncio.gather(*[asyncio.to_thread(half.ask, "Nobody is there yet.") for half in (quick, slow, watch)])  # their first answer takes seconds
        quick.news += (known := await knows(arm))
        watch.news += known
        now = types.SimpleNamespace(runs="", next="", words="", held=False, learns=None)
        yield functools.partial(do, arm, quick, slow, watch, told, now), functools.partial(arm.call_tool, "stop", {}), functools.partial(meanwhile, arm, quick, now)
        if now.learns:
            await now.learns


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("order", nargs="*", help="what to do. Without that it asks you")
    ap.add_argument("--port", type=int, default=8013)
    args = ap.parse_args()

    def tell(layer, text="", program="", **_):
        if text := program or text:
            print(f"{time.monotonic() - began:5.1f} s  {layer}  " + text.strip().replace("\n", "\n            "), flush=True)
    async with layers(args.port, tell) as (do, stop, meanwhile):
        began = time.monotonic()
        if args.order:
            return await do(" ".join(args.order))
        print("Say what you want, also while the arm is at something. Enter alone stops it, and so does F1, in any window")
        lines, loop = asyncio.Queue(), asyncio.get_running_loop()

        def read():
            for line in sys.stdin:
                loop.call_soon_threadsafe(lines.put_nowait, line.strip())
            loop.call_soon_threadsafe(lines.put_nowait, None)
        threading.Thread(target=read, daemon=True).start()
        while True:
            print("> ", end="", flush=True)
            if (order := await lines.get()) is None:
                return
            if order:
                began, job, later = time.monotonic(), asyncio.create_task(do(order)), []
                while not job.done():
                    typed = asyncio.create_task(lines.get())
                    await asyncio.wait({job, typed}, return_when=asyncio.FIRST_COMPLETED)
                    if not typed.done():
                        typed.cancel()
                    elif not (text := typed.result()):
                        await stop()
                    elif (said := await meanwhile(text, tell)) == LATER:
                        later.append(text)
                        print("       It will do that after this")
                    else:
                        print("      ", said)
                job.result()
                for text in later:
                    lines.put_nowait(text)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except* Gone as e:
        while isinstance(e, BaseExceptionGroup):
            e = e.exceptions[0]
        print(e)
    except* httpx2.TransportError:
        print("The arm's server isn't there (any more). Start that first: see the top of this file")
    except* KeyboardInterrupt:  # the arm has stopped by now
        pass
    sys.stdout.flush()
    os._exit(0)  # not after the thread that still reads the keyboard
