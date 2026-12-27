"""The arm's brain. It sees, it never turns off, and it chooses every single move.

    uv run --project vla agent/server.py --names     a simulated arm, or with --real and --camera yours
    uv run agent/brain.py "stand the dominoes up in a row and knock them over"
    uv run agent/brain.py --stay                      goes on for good, and does what you say to agent/ears.py

Several sessions of Opus take turns. Every second the next one gets the newest pictures, also while the arm moves, and answers two questions: is what the arm does
now working, and which short move comes next? So nobody waits for a thought: the next move is chosen before the last one ends, by pictures that are a few seconds old.
What two of them in a row see go wrong is broken off. What has failed stays in front of all of them, and the very same move isn't made twice. Whoever talks to the arm
meanwhile is heard within seconds, and the next move goes by that.

One more looks back: it sees each move that is over in a strip of pictures, from just before the jaws closed or let go until a few seconds after, and keeps the notebook that all
of them read before each move, agent/notebook.txt. So what went wrong, or only just went well, goes better the next time, also on another day.

It uses your Claude Code login.
"""
import argparse
import ast
import asyncio
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from mcp.client import Client

EVERY, MINDS = 1., 4  # s between two looks, and how many take turns. One of them is kept free for when a move has ended or somebody has said something
FIRST = [("see()", "a first look")]
LOG = Path(__file__).parent / "logs" / "brain.jsonl"
BRAIN = """You are the brain of a robot arm at a desk: awake all the time, and the only one who decides. About once a second one of you gets the newest pictures, also while the arm moves, and answers at once. You remember nothing yourself: all that is known is in the message.

You see up to three pictures: from above the desk, with the arm's base at the top (its left is on the right of that picture); from the wrist, past the two fingers down at the desk; and from the side. On the first two is drawn what the arm BELIEVES: numbered outlines, yellow for what lies, green for what stands or is open, and white crosses with their place in mm. The arm goes only by that list. Where a thing has no number, or the list calls it something else than it is, the list is wrong: then have it look with see(x, y), or tell it the name. An outline that is only off is no reason for that: hold and stand look from near by themselves before they take anything, and stand, topple and pour look again at the end. What the arm hides, you can't judge. Whether it holds something it feels itself, so there go by "In its jaws": what lies under the open hand only looks as if it was held.

Places are (x, y) in mm: x ahead of the arm's base, y to its left. The hand works from 12 to 33 cm out, leaning it gets to 42, and from 60 deg on its right to 100 on its left. KNOWN

Its moves:
MOVES

If none of them will do, you can write up to six lines of Python out of its smaller ones: reach(x, y, z, tilt=0, roll=-90) with z mm over the desk, feel(x, y, z) down until something stops it, jaws(mm) and jaws(0) to close them, stroke([(x, y, z), ...], speed=60), wait(s), and print().

Your notebook is what you have learnt from watching your own moves, also on other days. Go by it when you choose a move, its place and its adjustments: it knows this arm better than you do.

What the person says last counts most, also when it changes or ends what they wanted before. They may have said it while the arm was at something else. It was heard by a machine, so a word may be a wrong one that only sounds like it. After they have stopped the arm, do only what they say after that: if it isn't an order, answer them, and next is [].

How to do well:
- One move at a time, the one that brings the order furthest. Think of what comes after it: leave room for the hand, and don't put things where they will be in the way.
- If something didn't work, find out why, from the pictures and from what was seen of it, and do it another way. The same again gives the same.
- Things that touch: take both at once if together they are less than 65 mm wide, take one by its ends, or push them apart with nudge().
- For a row of things that shall knock each other over, stand the farthest up first, at 351 mm out, and each next one 18.5 mm nearer to the arm than the one before really stands, by the list, all in one straight line from its base. Knock the farthest one over, towards the arm.
- A clear cup shows what is in it. Count what should be there before you say it is done.
- Outlines are a few mm off, and so is everything that the arm puts down: that doesn't matter. Don't look again only for that, and don't weigh things for long: they wait for you.

Answer with one line of JSON and nothing else:
{"see": "what matters in these pictures, in at most 12 words", "ok": true, "next": ["hold(3)", "into(1)"], "why": "at most 10 words", "say": "", "done": false}
ok: false only if what the arm is doing right now is surely going wrong or has no point any more. It is broken off then. While it goes as intended, or if you can't tell, true.
next: the move that comes when the present one is over, on the assumption that it works out as intended, and if that is clear already also the one after it. They start at once, without another question. If no move is running, the first starts now. [] only if you really have to see first how this one ends.
say: only if the person has just said something and nobody has answered yet: your answer to them, in one short friendly sentence. Otherwise "".
done: true only if you see in the pictures that all of the order is done and nothing is left to do."""
REVIEW = """You are the memory of a robot arm at a desk. After each of its moves you see how that went, and you keep its notebook. That is all it still knows by its next move, and on another day: whoever chooses the moves sees single pictures, reads the notebook, and remembers nothing else. So it gets better at handling things only by what you write.

Each sheet has six pictures of the same moment, in time from left to right, first the upper three, with the seconds in their corners. 0 is when the jaws began to close on something, or to let go of it. They open slowly, so it is free about half a second later. The hand has a fixed finger and one that swings.

Look closely, picture by picture, at what the thing does: does it lean, wobble, slide, turn or jump, which way, and at which moment? What touches it then? How near was that to going wrong? Do that also if the move worked: most of what there is to learn is in how it only just worked. The pictures count more than what the arm says of itself.

Its moves, with what can be adjusted in them:
MOVES

Then put the notebook right:
- Write what makes the next such move go better, as something to do: with which adjustment, at which distance or side, for which kind of thing. With numbers, and how often that has gone well or not so far, like "3 of 4".
- Only what will be true on another desk too, with these things elsewhere. So no numbers of things, no places of today, nothing about what is left to do.
- One line for each lesson, at most 35 words. If you know better now, or have counted one more, strike the old line and write it anew. Strike what has turned out wrong, or says the same as another. At most 20 lines in all.
- One time proves little: change an adjustment by small steps, and say so if you only guess.
- If there is nothing new, write nothing.

Answer with one line of JSON and nothing else:
{"saw": "how it went, by the pictures, in at most 25 words", "strike": [3], "write": ["..."]}"""


class Mind:
    """One Opus that stays open. It starts afresh for every question, so it stays quick, and none of its old thoughts stand in the way."""

    def __init__(self, system, model="opus", effort="low"):
        self.p = subprocess.Popen([shutil.which("claude"), "-p", "--model", model, "--effort", effort, "--system-prompt", system, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                                   "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", cwd=tempfile.gettempdir())
        self.busy = threading.Lock()

    def say(self, content):
        self.p.stdin.write(json.dumps(dict(type="user", message=dict(role="user", content=content))) + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            said = json.loads(line)
            if said["type"] == "result":
                return said.get("result") or ""
        raise RuntimeError("Claude has ended")

    def ask(self, text, pictures):
        with self.busy:
            said = self.say([*[dict(type="image", source=dict(type="base64", media_type=p.mime_type, data=p.data)) for p in pictures], dict(type="text", text=text)])
            threading.Thread(target=self.forget, daemon=True).start()
        return said

    def forget(self):
        with self.busy:
            self.say([dict(type="text", text="/clear")])


def voice():
    """Windows' own voice: a function that says something, and doesn't wait for the end of it."""
    p = subprocess.Popen(["powershell", "-NoProfile", "-Command", "Add-Type -AssemblyName System.Speech; $v = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                          "while ($line = [Console]::In.ReadLine()) { $v.Speak($line) }"], stdin=subprocess.PIPE, text=True)
    return lambda words: (p.stdin.write(" ".join(words.split()) + "\n"), p.stdin.flush())


def answer_in(said):
    """The JSON in it, or None."""
    for found in re.findall(r"\{.*\}", said, re.S):
        try:
            return dict(see="", ok=True, next=[], why="", say="", done=False, saw="", strike=[], write=[]) | json.loads(found)
        except ValueError:
            continue


class Brain:
    def __init__(self, arm, minds, memory, stay=False, aloud=None):
        self.arm, self.minds, self.memory, self.stay, self.aloud, self.began = arm, minds, memory, stay, aloud, time.time()
        self.reviews = set()
        self.orders, self.answered = [], True  # what the person has said, when, and whether they have heard anything back
        self.past, self.now, self.since, self.next = [], "", time.time(), []  # what has been done, what the arm is at, since when, and what comes then: (move, why)
        self.stopped = False  # somebody has stopped the arm, and hasn't said anything since
        self.against, self.done, self.latest, self.valid = 0, 0, 0, 0  # how many in a row were against it, and for its being done. The pictures of the last answer are from latest, and those from before valid count no more

    def note(self, what, **more):
        line = dict(at=round(time.time(), 2), t=round(time.time() - self.began, 1), what=what, **more)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        print(f"{line['t']:6.1f}  {what:5}  " + "  ".join(f"{v}" for v in more.values() if v != ""), flush=True)

    def story(self, seen):
        now = time.time()
        said = "\n".join(f"{now - when:.0f} s ago: {words}" for when, words in self.orders)
        past = "\n".join(f"{i + 1}. {move}: {came}" for i, (move, came) in [*enumerate(self.past)][-20:]) or "nothing yet"
        at = f"{self.now}, for {now - self.since:.0f} s. It says: {'; '.join(seen['said'][-3:]) or 'nothing yet'}" if self.now else "nothing. It waits for your move"
        return (f"Your notebook:\n{seen['learnt'] or 'still empty'}\n\nWhat the person said:\n{said}\n{'They have no answer to the last of that yet.' if not self.answered else ''}\n\nMoves so far, and what came of them:\n{past}\n\nThe arm is at: {at}\n"
                f"In its jaws: {seen['holds'] or 'nothing'}\nChosen to come next: {', then '.join(move for move, _ in self.next) or 'nothing yet'}\n\nWhat it believes lies on the desk:\n{seen['desk']}")

    async def glance(self):
        text, *pictures = (await self.arm.call_tool("glance", {})).content
        seen = json.loads(text.text)
        for when, words in seen["orders"]:
            if when > max(self.began, *[at for at, _ in self.orders[-1:]], 0):
                self.orders.append([when, words])
                self.answered, self.stopped, self.done, self.next, self.valid = False, False, 0, [] if self.past else FIRST, when  # what was thought before that counts no more
                self.note("heard", words=words)
        if seen["stopped"] and not self.stopped:
            self.stopped, self.next, self.valid = True, [], time.time()
            self.orders.append([time.time(), "(pressed the stop key)"])
            self.note("halt", why="somebody has stopped the arm. It waits for what they say")
            if self.aloud:
                self.aloud("Stopped. What now?")
        elif self.stopped and not seen["stopped"]:
            self.stopped = False
            self.orders.append([time.time(), "(pressed Go on)"])
        return seen, pictures

    async def think(self, mind):
        """One look and one answer. What the pictures showed counts, not when the answer came: a slow one never overrules a newer one."""
        try:
            asked = time.time()
            seen, pictures = await self.glance()
            if self.stopped:
                return
            said = answer_in(await asyncio.to_thread(mind.ask, self.story(seen), pictures))
        except Exception as no:
            return self.note("lost", why=repr(no)[:200])
        if not said or asked < max(self.latest, self.valid):  # that was about a move that is over, or that it has failed isn't in it yet
            return
        self.latest = asked
        moves = [move.strip() for move in ([said["next"]] if isinstance(said["next"], str) else said["next"] or [])[:2] if move.strip()]
        self.note("think", took=f"{time.time() - asked:.1f} s", see=said["see"], next=", then ".join(moves), why=said["why"], ok="" if said["ok"] else "STOP", done="DONE" if said["done"] else "")
        if said["say"] and not self.answered:
            self.answered = True
            self.note("say", words=said["say"])
            if self.aloud:
                self.aloud(said["say"])
        self.next = [(move, said["why"]) for move in moves] or self.next
        self.done = self.done + 1 if said["done"] else 0
        self.against = 0 if said["ok"] or not self.now else self.against + 1
        if self.against == 2:
            self.note("stop", why=said["see"])
            await self.arm.call_tool("enough", {})

    async def look_back(self, i):
        """What can be learnt from move number i, which has just ended?"""
        try:
            sheets, *pictures = (await self.arm.call_tool("replay", {})).content
            if not pictures:
                return
            async with self.one_by_one:  # each goes by what the one before has written
                notes, (move, came), before = (await self.arm.call_tool("learnt", dict(write=[], strike=[]))).content[0].text, self.past[i], self.past[max(0, i - 8):i]
                said = answer_in(await asyncio.to_thread(self.memory.ask, f"The notebook:\n{notes or 'still empty'}\n\nThe moves before:\n" + ("\n".join(f"{m}: {c}" for m, c in before) or "none")
                                                         + f"\n\nThe move that you see: {move}\nWhat the arm says came of it: {came}\nThe sheets: {'; '.join(json.loads(sheets.text))}", pictures))
                if not said:
                    return
                if said["write"] or said["strike"]:
                    await self.arm.call_tool("learnt", dict(write=said["write"], strike=said["strike"]))
            self.past[i] = move, f"{came} / Seen in the pictures: {said['saw']}"
            self.note("learn", move=move.replace("\n", " / ")[:60], saw=said["saw"], write="".join(f"\n        + {line}" for line in said["write"]), strike=f"strikes {said['strike']}" if said["strike"] else "")
        except Exception as no:
            self.note("lost", why=repr(no)[:200])

    async def look_on(self):
        """The part that never turns off."""
        jobs, last, event = set(), 0, None
        while True:
            free = [mind for mind in self.minds if not mind.busy.locked() and mind.p.poll() is None]
            new = event != (event := (len(self.past), len(self.orders)))  # a move has ended, or somebody has said something
            if self.orders and self.done < 2 and not self.stopped and free and (new or time.time() - last > EVERY and len(free) > 1):
                last = time.time()
                jobs.add(job := asyncio.create_task(self.think(free[0])))
                job.add_done_callback(jobs.discard)
                await asyncio.sleep(.05)  # until it is busy
            elif new:
                event = None  # as soon as one is free
            if not self.orders or self.done > 1 or self.stopped:
                await self.glance()  # has somebody said something?
                await asyncio.sleep(.3)
            await asyncio.sleep(.05)

    def again(self, move):
        """Has the very same move failed since anything else has worked?"""
        for was, came in reversed(self.past):
            if not came.startswith("FAILED"):
                return False
            if was == move:
                return True

    async def go(self, most=900):
        """The part that acts: one chosen move after another."""
        if self.aloud and self.stay:
            self.aloud("I'm listening.")
        self.next, self.one_by_one = FIRST, asyncio.Lock()
        eyes = asyncio.create_task(self.look_on())
        try:
            while not eyes.done() and (self.stay or self.done < 2 and time.time() - self.began < most):
                if not self.next or self.done > 1 or self.stopped or not self.orders:
                    await asyncio.sleep(.02)
                    continue
                (move, why), *self.next = self.next
                try:
                    ast.parse(move)
                except SyntaxError as no:
                    self.past.append((move, f"FAILED: that isn't Python: {no}"))
                    self.next = []
                    continue
                if self.again(move):
                    self.past.append((move, "FAILED: not made, since just this has failed before. Another way"))
                    self.next = []
                    self.note("no", move=move)
                    continue
                self.now, self.since, self.against, self.valid = move, time.time(), 0, time.time()
                self.note("move", move=move.replace("\n", " / "), why=why)
                said = (await self.arm.call_tool("act", dict(program=move))).content[0].text
                broke = "something else is wanted" in said or "Somebody stopped" in said
                failed = "The program ended there" in said or "ran into something" in said
                came = " / ".join(said.splitlines())
                came = (f"BROKEN OFF: {came}" if broke else f"FAILED: {came}" if failed else f"worked: {came}")[:400]
                self.now, self.since = "", time.time()
                if failed or broke:
                    self.next, self.valid = [], time.time()  # those were for the case that it works
                self.past.append((move, came))
                self.note("came", came=came)
                if not move.startswith(("see(", "name(")) and "Somebody stopped" not in said:  # those only look
                    self.reviews.add(job := asyncio.create_task(self.look_back(len(self.past) - 1)))
                    job.add_done_callback(self.reviews.discard)
                if "Somebody stopped" in said and not self.stay:
                    break
        finally:
            eyes.cancel()
        self.note("end", moves=len(self.past), done=self.done > 1)


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("order", nargs="?", default="")
    ap.add_argument("--stay", action="store_true", help="don't end when that is done: wait for what somebody says next")
    ap.add_argument("--known", default="", help="what else it should know about this desk, like where something stands in the arm's way")
    ap.add_argument("--aloud", action="store_true", help="say its answers, with Windows' voice")
    ap.add_argument("--port", type=int, default=8013)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--most", type=float, default=900, help="s after which it ends in any case, unless it stays")
    args = ap.parse_args()
    async with Client(f"http://127.0.0.1:{args.port}/mcp", read_timeout_seconds=600) as arm:
        moves = (await arm.call_tool("moves", {})).content[0].text
        minds = [Mind(BRAIN.replace("MOVES", moves).replace("KNOWN", args.known), args.model) for _ in range(MINDS)]
        memory = Mind(REVIEW.replace("MOVES", moves), args.model, "medium")
        LOG.parent.mkdir(exist_ok=True)
        brain = Brain(arm, minds, memory, args.stay, voice() if args.aloud else None)
        if args.order:
            await arm.call_tool("order", dict(words=args.order))  # that also ends an old stop
        await brain.go(args.most)


if __name__ == "__main__":
    asyncio.run(main())
