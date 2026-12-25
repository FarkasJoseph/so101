"""Say what you want, and the arm does it as quickly as it can. There are three layers, and each wakes the next one only where it is at its end:

    0  code    finds things by their names, plans, moves, checks that with the camera and tries once more: server.py's move()
    1  Haiku   turns a sentence into such moves, in about 0.6 s. It can't see, and says so when it would have to
    2  Opus    looks, thinks and writes a program for all the rest. What it works out it can keep as a new move, which layer 1 has from then on

    uv run --project vla agent/server.py --names     a simulated arm, or with --real and --camera yours
    uv run agent/quick.py                            then, in a second terminal: say something. Ctrl+C stops the arm

It uses your Claude Code login, for both of them.
"""
import argparse
import asyncio
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx2
from mcp.client import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

LOOK = "LOOK"
QUICK = f"""You are the quick half of a robot arm at a desk. You turn what a person says into a short Python program for it, and answer with nothing but that program. You can't see the desk. There is one move:

move("red pen", "far left of", "blue cup")   takes the first thing and puts it down there

Where it goes is "on", "next to", "left of", "right of", "in front of" or "behind". With "far " before the last four it goes further away. A camera finds the things by the words you give it: use the person's own, with a colour if they said one, but without "the" or "my". Left and right are the arm's own, and the person means that too. You may be told of more moves that it has learnt. Use them just like that one.

The other half of you is slow, but it can see and think. Answer only {LOOK} to wake it, if the person asks for anything that isn't exactly one or more of these moves, or if it takes a look at the desk to know what they mean. Never make do with a move that is only something like it.

You are told when a program of yours fails. If the camera didn't know a thing by its name, answer with the program once more, and a more common word for that thing. After any other failure answer {LOOK}."""
SLOW = """You are the slow half of a robot arm at a desk, the one that can see and think. The quick half gets every order first, and only passes on what it couldn't do, with what it has tried. Do what the person asked: they stand there and wait.

The quick half learns from you. So use the run_by_name tool, and write what you do as a function whose parameters are names of things, mostly out of move() and find(). Call it, and keep() it in the same program, after that call: it only gets there if it has worked. For example:

def gather(a, b, goal):
    "Puts two things next to a third."
    move(a, "next to", goal)
    move(b, "next to", goal)
gather("pen", "ruler", "cup")
keep(gather)

Use the run tool, and pixels, only where that can't work. At the end say in one short sentence what came of it."""


class Half:
    """A Claude that stays open, so that it answers at once and remembers what was said."""

    def __init__(self, model, system, *tools):
        self.p = subprocess.Popen([shutil.which("claude"), "-p", "--model", model, "--effort", "low", "--system-prompt", system, "--tools", "", *tools, "--strict-mcp-config", "--setting-sources", "",
                                   "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", cwd=tempfile.gettempdir())
        self.news = []  # what has happened since it was last asked

    def ask(self, text):
        self.p.stdin.write(json.dumps(dict(type="user", message=dict(role="user", content="\n\n".join([*self.news, text])))) + "\n")
        self.p.stdin.flush()
        self.news = []
        for line in self.p.stdout:
            said = json.loads(line)
            if said["type"] == "result":
                return said["result"]
            for part in said["message"]["content"] if said["type"] == "assistant" else []:
                if program := part.get("input", {}).get("program"):
                    tell(2, program)
        raise SystemExit("Claude has gone: does  claude  work in this terminal?")


def program_in(text):
    """Without what it may have said around it."""
    return (re.findall(r"```(?:python)?\n(.*?)```", text, re.S) or [text])[-1].strip()


def tell(layer, text):
    print(f"{time.monotonic() - began:5.1f} s  {layer}  " + text.strip().replace("\n", "\n            "), flush=True)


async def run(arm, program):
    """Returns what the arm said, and whether the program got to its end."""
    said = (await arm.call_tool("run_by_name", dict(program=program))).content[0].text
    tell(0, said)
    return said, "The program ended there" not in said and "ran into something" not in said and "Somebody stopped" not in said


async def knows(arm):
    """The moves that were kept."""
    return re.findall("^It knows (.*)", (await arm.call_tool("look", {})).content[0].text, re.M)


async def do(arm, quick, slow, ask):
    global began
    began, tried = time.monotonic(), ""
    program = program_in(await asyncio.to_thread(quick.ask, ask))
    for _ in range(3):
        if LOOK in program:
            break
        tell(1, program)
        said, good = await run(arm, program)
        if good or "Somebody stopped" in said or "ran into something" in said:
            quick.news.append(f"(That did it.)" if good else f"(That ended with: {said})")
            slow.news.append(f"(The person asked: {ask}\nThe quick half ran:\n{program}\nand that said: {said})")
            return
        tried += f"\n\nThe quick half tried this:\n{program}\nand that ended with: {said}"
        program = program_in(await asyncio.to_thread(quick.ask, f"That ended with: {said}"))
    tell(1, "wakes the slow half")
    before, said = await knows(arm), await asyncio.to_thread(slow.ask, ask + tried)
    tell(2, said)
    new = [k for k in await knows(arm) if k not in before]
    quick.news.append(f"(The slow half did that. It says: {said})" + "".join(f"\n(The arm knows another move now: {k})" for k in new))


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ask", nargs="*", help="what to do, instead of asking you")
    ap.add_argument("--port", type=int, default=8013)
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/mcp"
    patient = create_mcp_http_client(timeout=httpx2.Timeout(30, read=None))  # a call that times out would stop the arm
    async with Client(streamable_http_client(url, http_client=patient)) as arm:
        quick = Half("haiku", QUICK)
        slow = Half("opus", SLOW, "--mcp-config", json.dumps(dict(mcpServers=dict(arm=dict(type="http", url=url, timeout=3600000)))), "--allowedTools", "mcp__arm")
        await asyncio.gather(*[asyncio.to_thread(half.ask, "Nobody is there yet.") for half in (quick, slow)])  # their first answer takes seconds
        quick.news += [f"(The arm also knows this move: {k})" for k in await knows(arm)]
        for ask in args.ask:
            print(">", ask)
            await do(arm, quick, slow, ask)
        while not args.ask and (ask := (await asyncio.to_thread(input, "> ")).strip()):
            await do(arm, quick, slow, ask)


if __name__ == "__main__":
    asyncio.run(main())
