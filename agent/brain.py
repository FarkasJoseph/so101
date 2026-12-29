"""The arm's brain. It sees, it remembers, and it chooses every single move.

    uv run --project vla agent/server.py --real --names --camera USB --wrist Innomaker --side LifeCam --alone     your arm: see README.md
    uv run agent/brain.py "stand the dominoes up in a row and knock them over"
    uv run agent/brain.py --stay                      goes on for good, and does what you say to agent/ears.py

One Opus stays awake through the whole job and keeps all of it in mind: each move, what came of it, and how that looked. As soon as something has happened it is told, with
the newest pictures, while the arm is already at the next move. So it thinks ahead, and hardly anybody waits for a thought. What it answers is the plan from there on: the
next few moves, and what to do at once if the present one fails. Whoever talks to the arm is heard at any time, and the plan starts anew with that.

What will help on another day too it writes into a notebook, agent/notebook.txt, and reads that when it wakes up.

It uses your Claude Code login.
"""
import argparse
import ast
import asyncio
import base64
import contextlib
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import Future
from difflib import SequenceMatcher
from itertools import count
from pathlib import Path

import numpy as np
from mcp.client import Client


HERE = Path(__file__).parent
EVERY = 5  # s: while a move takes longer than that and nothing else happens, it has another look at it
SETTLES = .9  # s after the jaws have moved, until one sees what has come of it
COPIES = 6  # of the desk that can be at a program at once. Each takes 0.6 GB
SHAKEN = 3  # more copies that it goes through each program in, with all of the desk a little otherwise
LOOKS = "see(", "name(", "snap(", "print("  # moves that change nothing on the desk
MOST = 500  # pictures that one conversation can hold. After that it starts a new one, with the story so far in words
LOG = HERE / "logs" / "brain.jsonl"
FILMS = HERE / "logs" / "dreams"  # what it imagines, for the page: twin.py draws them, and the newest MANY stay
MANY = 300
KNOWN = HERE.parent / "calibration" / "desk.txt"
PAGE = "127.0.0.1", int(os.environ.get("LIVE_PORT", 8020)) + 1  # live.py
BRAIN = """You are the brain of a robot arm at a desk, and the only one who decides. You remember this whole conversation: everything that the arm has done here, how that went and what you thought. As soon as something has happened you are told, mostly while the arm is already at its next move. So you think ahead, and it needn't wait for you.

With each message you see what it is like now: from above the desk, with the arm's base at the top (its left is on the right of that picture); from the wrist, past the two fingers down at the desk, with a red cross on the spot that is right under the middle between the fingertips; from the side; and, if the fingertips are in that one, a close-up of them between two thin plumb lines. On the first two is drawn what the arm BELIEVES: numbered outlines, yellow for what lies, green for what stands or is open, and white crosses with their place in mm. The arm goes only by that list. Where a thing has no number, or the list says something else than you see, the list is wrong: then have it look with see(x, y), or put that right with name(). An outline that is only off is no reason for that: hold and stand look from near by themselves before they take anything, and stand, topple and pour look again at the end. What the arm hides, you can't judge. Whether it holds something it feels itself, so there go by "In its jaws", unless you see them empty twice.

After a move in which the jaws closed on something or let go of it you also get sheets of six pictures of just that, in time from left to right, first the upper three, with the seconds in their corners. 0 is when the jaws began to move. That is how you learn what this arm really does: look at how the thing behaves in them, also when the move has worked.

Places are (x, y) in mm: x ahead of the arm's base, y to its left. The hand works from 12 to 33 cm out, leaning it gets to 42, and from 60 deg on its right to 100 on its left. KNOWN

Your body: a base that turns, three joints that all bend in the upright plane through it, a wrist that turns about the hand's own axis, and two fingers side by side, of which only one moves. So the hand points down (tilt 0), away from the base (tilt 90, level) or anything between, never sideways or back.
- How far out the fingertips get. Pointing down: 9 to 31 cm at the desk, 13 to 26 cm at z 80, nowhere above z 110. Tilt 30: 13 to 38 cm at the desk, 16 to 31 at z 160. Tilt 60: 22 to 43 cm at the desk. Level: 26 to 43 cm at z 45, which is as low as it gets, 21 to 43 at z 160.
- roll goes from -135 to 50 and no further. Pointing down, the jaws close along the direction bearing + roll over the desk (bearing: of the place, seen from the base). So they close across a thing with its long side towards T at roll = T - bearing - 90, or 180 more or less than that. Level, roll -90 has the fingers side by side, to go round what stands, and roll 0 one above the other.
- What it holds turns with the hand. Taken from above and then brought level with the same roll, the end that pointed away from the base points up, and the end that pointed to it down. Each deg more of roll turns it one deg counter-clockwise, seen from the base.
- As the jaws open only the one finger goes. The other one, on the left at roll -90, still touches what they held, and takes it along if the hand doesn't first move off to that side.
- The cable of the wrist's camera hangs in a loop beside the hand, and drags along what stands there, like a cup's rim. At roll -90 the loop is behind the hand. Turned past 0 it is some 5 cm to the side of the fingers, and only 3 cm higher than their tips. Your imagination knows nothing of it.

Its moves:
MOVES

If none of them will do, write your own program: Python, as long as it has to be, also with loops, try and except to go through several places or angles, and functions. It has these moves and smaller ones: reach(x, y, z, tilt=0, roll=-90) with z mm over the desk, which returns the tilt that the hand really has there (from 27 cm out on it can't point straight down, and leans), feel(x, y, z, tilt=0, roll=-90) slowly and straight there, down, sideways or outwards, until something stops it, which returns how many mm it still had to go, sink(z) straight down from where it is, jaws(mm), and jaws(0) to close them, which returns how wide that is what they hold, or jaws(0, gently=True) with much less force, stroke([(x, y, z), ...], tilt=0, roll=-90, speed=40) through all of these in one go, in mm a second, and wait(s). sees("the bottle is right between the open fingertips") asks quick eyes whether that is so in the pictures from now, in about 2 s: True, False, or None if they can't tell. Where a program of yours could go wrong unseen, let it ask before it goes on. snap() or snap(wrist=True) takes a large picture for you, and mm((px, py), wrist=True) says where on the desk a pixel of that is, for what you want to measure. What it prints you get too. The moves are made of others, like stand_up() and lift_flat(): print(code(stand_up)) shows how one works, change(stand_up, "a piece of its text", "another piece") alters it from then on, and keep(stand_up) for other days too, once that has proved itself. When a move goes wrong in the same way twice, don't go round it: read it, and mend it.

You can imagine. "imagine" takes up to four programs, and goes through each in a copy of the desk with physics in it, while the arm goes on. There they begin with how things will be once the arm is through with its present move, so try the next step while it is still at the one before. About 5 s later you are told what the jaws got hold of there, what tipped over and what touched it then, how hard a finger pressed on things, and where all of it ended up, with six pictures from the side. Some seconds later you also hear how it ended in three more copies, with all things a few mm off, smoother or rougher, lighter or heavier: what doesn't end the same in all of them mostly goes wrong for real, so break it off then, if the arm is at it already. Do that before the arm does something new that none of its moves does, above all if that can't be undone, or has gone wrong before: imagine different ways at once, or one way with different numbers, and do the one that works in all copies. If none does, see why in the pictures.
A function stays once a program has defined it, also if the arm has never got to that one, or you have only imagined it. So write it once, with what may have to change as its arguments, and after that only call it: imagine ["def lean(n, to, deg): ...\nlean(8, 1, 62)", "lean(8, 1, 68)", "lean(8, 1, 74)"], and then next is ["lean(8, 1, 68)"]. Things are there as the list has them, so put that right first, and tell with shape() what they are made of, if that isn't one block. It knows about shapes, reach, weight and falling, but nothing breaks there: you have to tell from the N whether a thing takes that. What is solid takes all that the jaws can do, but thin plastic, glass, paper or a shell cracks or dents from about 8 N where a finger presses on it with nothing right behind. Nor does it know how smooth or how heavy a thing is, and the real hand is up to 1 cm off: so choose a way that leaves room for that. A program of your own is also imagined as the arm begins it, and you hear of it at once if something goes wrong there.

What the person says last counts most, also when it changes or ends what they wanted before. It was heard by a machine, so a word may be a wrong one that only sounds like it. After they have stopped the arm, do only what they say after that: if it isn't an order, answer them, and next is [].

Your notebook, from other days. It knows this arm better than you do, but the arm may have changed since:
NOTEBOOK

How to do well:
- Say what you want with put(), and leave the how to it. It goes through all the grips, places in between and pushes in thought, quicker than you can, and only begins if the whole way works. If it refuses, it says what stands against that and what would work: go by that. hold(), lay(), stand() and topple() each do one part of it, for when you want to see something in between.
- Plan the whole job, and then the next few moves in such an order that none is in the way of a later one: leave room for the hand.
- When the arm has nothing to do, it stands still for as long as you think. So then answer at once, with a move that is needed in any case, and work out what is difficult in your next answer, while it is at that.
- Once something goes wrong, find out from the pictures why, and do it in a way that takes care of that. If it goes wrong the same way twice, that isn't chance: don't try it a third time before you know the cause. Have a closer look, measure, or try something small.
- What has gone wrong you put right yourself: that something falls over or lies askew does no harm, and there may be nobody beside the arm. Only break nothing: go gently about what is thin or brittle. That something can't be done, also if your notebook says so, only means that it hasn't worked yet the way it was tried, and you have learnt more since. So imagine other ways, four at once, and then four more. Ask the person for a hand only once a dozen have failed there.
- When the same comes for one thing after the other, write it once, with until(), and let it run through: until(lambda: those('domino'), lambda n: (hold(n), into(1))). The arm then never waits for you in between. Say which one and where by those() and nearer(), as the list is at that moment, never by a number from now: those change with every look. While it runs you watch, and plan the stretch after it. The moves only know what they measure, and are blind in between. You are the one who sees: when the pictures don't fit what a move says or does, or it does the same again, trust your eyes, say ok false at once and put it right yourself, also while the jaws hold something.
- stand() measures with the camera at the side whether what it holds is straight, puts that right, lets go, and looks whether it stands. That measure can be wrong. If you see in the close-up that the thing is upright while it says that it leans, break it off and let_go(). What no move measures itself and can't be undone, look at before.
- Of things that touch, or lie nearer than 13 cm to the base, until() makes room by itself: it slides one along the other, or outwards. With hold() alone you do that, by aside() or nudge().
- For a row of things that shall knock each other over, stand the farthest up first, so far out that all of them fit in where stand() works, and each next one nearer to the arm than the one before really stands, by the list, all in one straight line from its base: 16 to 18 mm nearer for dominoes. Knock the farthest one over, towards the arm.
- A clear cup shows what is in it. Count what should be there before you say it is done.
- Outlines are a few mm off, and so is everything that the arm puts down: that doesn't matter.

Answer with one line of JSON and nothing else:
{"see": "what matters now, in at most 15 words", "ok": true, "why": "at most 12 words", "next": ["hold(3)", "into(1)"], "else": ["see(300, 0)"], "imagine": [], "say": "", "learnt": "", "done": false}
see, why: people read them on a screen, so say it in everyday words, with the names of things, not their numbers.
ok: false only if what the arm is doing right now is surely going wrong or has no point any more. It is broken off then, and next comes right after that. Else true.
next: up to four moves that come when the present one is over, on the assumption that each works out. They start by themselves, one after the other, so end them where you have to see first how something went. If no move is running, the first starts now. [] only if you have to see first how the present one ends, or if nothing is left to do.
else: up to two moves that start at once if the present one fails, or [] if you would have to see it first.
imagine: mostly []. Else up to four programs to go through in your imagination now, each from how things will be once the present move is over. If the arm should wait for what comes of that, next is [].
say: your answer, in one short friendly sentence, if the person has just said something. Also if they have to know something, like that a part of it can't be done. Otherwise "".
learnt: mostly "". Only when you have just found out something about the arm or about a kind of thing, or the person has told you, that will help on another day and isn't in your notebook: one line for it, at most 35 words, with numbers and how often you have seen it, without the numbers and places of today.
done: true only if no move is running, and you see in the pictures that all of the order is done."""
EYES = """You are the eyes of a robot arm at a desk. The arm moves by a program that sees nothing itself, and asks you at a certain moment whether something is so. Go only by the pictures: the program says what it expects, and that is often wrong.

You see some of these: above, the desk from above, with the arm's base at the top; wrist, from the hand, past its two fingers down at the desk, and the red cross there is the spot right under the middle between the fingertips, however it looks; side, from the side; and close, the fingertips from the side, between two thin plumb lines. The camera at the side looks down a little. The hand has two fingers, a white one that moves and a dark one that doesn't. It holds only what is between the two tips. A clear plastic cup is hard to see, and shows what is in it.

Answer with one short line and nothing else:
yes
if it is so,
no: and what is so instead, in at most 12 words,
or, if no picture shows the place,
hidden

The arm doesn't wait for long. So answer at once, by your first impression, without thinking about it."""
MORNING = "(You have just woken up. Nobody wants anything yet, so next is []. This is what it looks like now, for when somebody does.)"
TIDY = """The job is over. It took {took:.0f} s. Where they went:
{times}

Put your notebook right now, for another day, by all that you have seen in this conversation. It says:
{notes}

Another day such a job should take less time. So look for what a better plan wouldn't have needed: something put down only to be taken up again, a look that told you nothing new, a wait for your next thought, two moves that could have been one. What you find goes into the notebook as a rule for any such job, with the seconds that it saves.
Strike only what has turned out wrong, what another line says as well, and what is only about today's desk. What this job had no use for stays as it is: other jobs will need it. Put counts right ("stood 9 of 11"). Each line at most 35 words, beginning with what it is about, and something to do or to mind. Write at most six new ones, those that will help most on other days, and leave at most 100 in the end. If you only guess, say so. Never write that something can't be done, or that the person has to do it: write which ways have failed, and which to try next.
Answer with one line of JSON and nothing else: {{"strike": [3, 5], "write": ["..."]}}"""


class Mind:
    """One Opus that stays open and remembers all that it has been told."""

    def __init__(self, system, model="opus", effort="low", kept=None):
        """kept: a file for each question with its pictures, its answer, and how long that took, to ask it again another way."""
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:  # with a full notebook it is too long for a command line
            f.write(system)
        self.file = Path(f.name)
        self.p = subprocess.Popen([shutil.which("claude"), "-p", "--model", model, "--effort", effort, "--system-prompt-file", f.name, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                                   "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--include-partial-messages"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", cwd=tempfile.gettempdir())
        self.kept, self.system, self.shown, self.size, self.busy = kept, system, 0, 0, threading.Lock()  # how many pictures it has seen, and how long the conversation is (tokens)

    def ask(self, text, pictures=(), hears=lambda words: None):
        """Its answer. hears: gets what there is of it, again and again while it is being written."""
        with self.busy:
            self.shown += len(pictures)
            content = [*[dict(type="image", source=dict(type="base64", media_type=p.mime_type, data=p.data)) for p in pictures], dict(type="text", text=text)]
            self.p.stdin.write(json.dumps(dict(type="user", message=dict(role="user", content=content))) + "\n")
            self.p.stdin.flush()
            words, asked, first = "", time.time(), None
            for line in self.p.stdout:
                said = json.loads(line)
                if said["type"] == "stream_event" and (more := said["event"].get("delta", {}).get("text")):
                    first = first or time.time() - asked
                    hears(words := words + more)
                if self.kept and said["type"] == "result":
                    with open(self.kept, "a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(at=asked, first=first, took=time.time() - asked, usage=said.get("usage"), answer=said.get("result"), content=content)) + "\n")
                if said["type"] == "result":
                    if said.get("is_error"):
                        raise RuntimeError(said.get("result") or "Claude couldn't answer")
                    self.size = sum(said.get("usage", {}).get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                    return said.get("result") or ""
            raise RuntimeError("Claude has ended")

    def end(self):
        with contextlib.suppress(OSError):
            self.p.stdin.close()
            self.file.unlink()


def judged(mind, claim, views):
    """Whether that is so in the pictures, True, False or None if they don't show it, and the words for it. It forgets that again at once, so it stays quick."""
    names, *pictures = views
    said = " ".join(mind.ask(f"The pictures are: {', '.join(json.loads(names.text))}. Is this so, right now? {claim}", pictures).split())
    mind.ask("/clear")
    return {"y": True, "n": False}.get(said[:1].lower()), said


class Imagination:
    """Copies of the desk with physics in them, see twin.py. One takes some seconds to start, and then goes through one program after the other."""

    def __init__(self, many=COPIES):
        self.jobs, self.n, self.over = queue.PriorityQueue(), count(), False
        self.copies = [self.another() for _ in range(many)]
        for k in range(many):
            threading.Thread(target=self.go, args=(k,), daemon=True).start()

    def another(self):
        return subprocess.Popen([sys.executable, str(HERE / "twin.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                env=os.environ | dict(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1"), creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))

    def run(self, belief, program, later=0):
        """What will come of that program, once one of them is free: {story, ends, said, sheet} or {error}. later: all that isn't so late comes first."""
        self.jobs.put((later, next(self.n), json.dumps(belief | dict(program=program)), came := Future()))
        return came

    def go(self, k):
        while not self.over:
            *_, line, came = self.jobs.get()
            if not came.set_running_or_notify_cancel():
                continue
            late = threading.Timer(60, (p := self.copies[k]).kill)
            late.start()
            try:
                p.stdin.write(line + "\n")
                p.stdin.flush()
                came.set_result(json.loads(p.stdout.readline()))
            except (OSError, ValueError) as no:  # it took too long, or is gone
                p.kill()
                came.set_result(dict(error=repr(no)[:200]))
                if not self.over:
                    self.copies[k] = self.another()
            late.cancel()

    def end(self):
        self.over = True
        for p in self.copies:
            p.kill()


def shaken(belief, rng):
    """That desk with all of it a little otherwise: as far off as the list mostly is (half of what it says about simulated desks is 4 mm off or more), smoother or rougher, lighter or heavier."""
    return belief | dict(off={n: rng.normal(0, (4, 4, 1.5)).tolist() for n in belief["things"]}, smooth=float(rng.uniform(.6, 1.3)), heavy=float(rng.uniform(.6, 1.8)))


def in_words(came):
    """What has come of a program in the imagination."""
    return came.get("error") or "\n".join([*came["story"], "At the end:", *came["ends"], *[f"How hard a finger pressed on things at worst: {came['pressed']}"] * bool(came["pressed"]), f"It said: {came['said'][-600:] or 'nothing'}"])


def otherwise(came, more):
    """In words, how a program ended in more copies of the desk, against the first one."""
    lines, first = [], dict(line.split(": ", 1) for line in came["ends"])
    kind = lambda how: re.match(r"[^\d-]*", how)[0]  # "stands", "lies on number", "is in clear plastic cup"
    for other in more:
        changed = ["it ended early, with: " + other["said"].splitlines()[-1][:150]] * ("ended there" in other["said"] and "ended there" not in came["said"])
        for line, (p, R), (q, Q) in zip(other["ends"], other["poses"].values(), came["poses"].values()):
            name, how = line.split(": ", 1)
            if kind(how) != kind(first[name]) or np.hypot(*np.subtract(p, q)) > 30 or abs(np.degrees(np.arcsin(np.clip(R[2][0], -1, 1)) - np.arcsin(np.clip(Q[2][0], -1, 1)))) > 10:
                changed.append(line)
        lines += ["In one of them " + "; ".join(changed[:4])] * bool(changed)
    return "\n".join([f"in {len(more) - len(lines)} of {len(more)} it ended the same", *lines])


def definitions(program):
    """{name: source} of the functions and imports of a program, also of a short function like far = lambda n: ..."""
    short = lambda n: isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda) and isinstance(n.targets[0], ast.Name)
    try:
        return {n.targets[0].id if short(n) else getattr(n, "name", None) or ast.unparse(n): ast.get_source_segment(program, n) for n in ast.parse(program).body
                if short(n) or isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))}
    except SyntaxError:  # it is about to be told
        return {}


def voice():
    """Windows' own voice: a function that says something, and doesn't wait for the end of it."""
    p = subprocess.Popen(["powershell", "-NoProfile", "-Command", "Add-Type -AssemblyName System.Speech; $v = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                          "while ($line = [Console]::In.ReadLine()) { $v.Speak($line) }"], stdin=subprocess.PIPE, text=True)
    return lambda words: (p.stdin.write(" ".join(words.split()) + "\n"), p.stdin.flush())


def answer_in(said):
    """The JSON in it, or None."""
    for found in re.findall(r"\{.*\}", said, re.S):
        try:
            return {"see": "", "ok": True, "next": [], "else": [], "imagine": [], "why": "", "say": "", "learnt": "", "done": False, "strike": [], "write": []} | json.loads(found)
        except ValueError:
            continue


def moves_in(said):
    return [move.strip() for move in ([said] if isinstance(said, str) else said or []) if move.strip()]


def went(spent):
    """Where the time of a job went, a line for each move and for each time that the arm stood still."""
    lines, last = [], None
    for began, ended, what in spent:
        if last and began - last > 2:
            lines.append(f"{began - last:.0f} s: nothing. It waited for your next move")
        lines.append(f"{ended - began:.0f} s: {' / '.join(what.splitlines())[:150]}")
        last = ended
    return "\n".join(lines)


class Brain:
    def __init__(self, arm, wake, stay=False, aloud=None, port=8013, moves="", learns=False, since=None):
        """wake(): a new Mind. moves: what the mind has been told of those. learns: whether learn.py goes through each job once it is over. since: when it began to listen, if that was before now."""
        self.arm, self.wake, self.mind, self.stay, self.aloud, self.began = arm, wake, wake(), stay, aloud, time.time()
        self.imagination, self.dreams, self.dreamt = Imagination(), set(), set()  # what it is imagining right now, and all programs that it has imagined
        self.ahead = None  # a task: how things will be once the present move is over
        self.playing, self.played, self.warned = None, None, set()  # a task: the copy goes on with the rest of the plan. Which plan that is, and of which of its moves the mind has heard already that they go wrong there
        self.written, self.doubts = {}, []  # {name: source} of what these have defined and the arm doesn't know yet. And (program, what is being found out about how sure it is)
        self.story, self.told, self.sheets = [], 0, []  # all that has happened, in words, how much of that the mind has been told, and the pictures of what it hasn't
        self.now, self.since, self.next, self.instead = "", time.time(), [], []  # what the arm is at, since when, what comes then, and what if that fails: (move, why)
        self.since_when = since or self.began
        self.heard, self.stopped, self.done, self.over = 0, False, False, False  # when the person has last said something, whether they have stopped the arm and said nothing since, whether all is done, and whether nothing comes after that
        self.eyes, self.looking, self.looked = Mind(EYES), asyncio.Lock(), 0  # quick ones, that only see, one question at a time, and the last claim that they have been asked about
        self.port, self.page = port, socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # of the arm's server, and the way to the arm's page
        self.moves, self.learns = moves, learns
        self.programs, self.lines, self.spent = [], [], []  # the moves of this job, each with what the arm believed when it began and what came of it, all that note() has said of it, and (from when, to when, what) it was at
        self.news, self.valid, self.begun = asyncio.Event(), 0, []  # answers to what was asked before valid count no more. begun: all moves so far
        self.spoke, self.echo = (0, ""), 0  # when it has last said what, and when the microphone has last caught that
        self.enough, self.tidying, self.idle = False, None, 1  # whether the mind itself has the present move broken off, the notebook's tidying, that nobody waits for, and after how many s it last looked again with nothing to do

    def note(self, what, **more):
        line = dict(at=round(time.time(), 2), t=round(time.time() - self.began, 1), what=what, **more)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        self.show(**line)
        print(words := f"{line['t']:6.1f}  {what:5}  " + "  ".join(f"{v}" for v in more.values() if v != ""), flush=True)
        self.lines += [words[:700]] * (what not in ("dream", "ahead"))

    def show(self, **line):
        """On the arm's page, with the plan as it is now. That is one packet: it waits for nobody, and is lost if there is no page."""
        with contextlib.suppress(OSError):
            self.page.sendto(json.dumps(dict(note=line, next=self.next, instead=self.instead, port=self.port)).encode(), PAGE)

    def speak(self, words):
        if self.aloud:
            self.spoke = time.time(), words
            self.aloud(words)

    def own(self, words):
        """Has the microphone caught its own voice? A short answer may well repeat some of its words."""
        heard, mine = [re.findall(r"\w+", text.lower()) for text in (words, self.spoke[1])]
        return time.time() - self.spoke[0] < 20 and len(heard) > 3 and SequenceMatcher(None, heard, mine, autojunk=False).find_longest_match().size >= .8 * len(heard)

    def tell(self, words, sheets=(), wakes=True):
        """Something has happened: the mind will be told. wakes: at once, and not only with the next news."""
        self.story.append(f"[{time.time() - self.began:.0f} s] {words}")
        self.sheets += sheets
        if wakes:
            self.news.set()

    async def listen(self):
        """Has the person said something, or stopped the arm?"""
        stopped = False
        while not self.over:
            was, text = stopped, (await self.arm.call_tool("glance", dict(pictures=False))).content[0].text
            try:
                seen = json.loads(text)
            except ValueError:  # the server has stumbled over something, and says over what. That mustn't end the job
                self.note("lost", why=text[:200])
                await asyncio.sleep(1)
                continue
            stopped = seen["stopped"]
            for when, words in seen["orders"]:
                if when > max(self.since_when, self.heard, self.echo) and self.own(words):
                    self.echo = when
                    self.note("echo", words=words)
                elif when > max(self.since_when, self.heard, self.echo):
                    self.next, self.instead = [] if self.begun else [("see()", "a first look")], []  # the mind needs a list to choose from
                    self.note("heard", words=words)
                    self.heard, self.valid, self.stopped, self.done = when, time.time(), False, False
                    if (moves := (await self.arm.call_tool("moves", {})).content[0].text) != self.moves:
                        self.tell("(You have practised meanwhile. These moves are new, or do more than before:\n" + "\n".join(line for line in moves.splitlines() if line not in self.moves.splitlines()) + ")")
                        self.moves = moves
                    self.tell(f"The person says: {words}")
            if stopped and not was:  # what the person has said since counts more, though the arm itself still waits for its button then
                self.stopped, self.next, self.instead, self.valid = True, [], [], time.time()
                self.note("halt", why="somebody has stopped the arm. It waits for what they say")
                self.tell("The person has pressed the stop key.")
                self.speak("Stopped. What now?")
            elif self.stopped and not stopped:
                self.stopped = False
                self.tell("The person has let the arm go on.")
            for c in seen["claims"]:
                if c["n"] > self.looked and c["when"] > self.began:
                    self.looked = c["n"]
                    self.dreams.add(look := asyncio.create_task(self.look(c)))
                    look.add_done_callback(self.dreams.discard)
            await asyncio.sleep(.2)

    async def look(self, c):
        """A move says what should be so now, or asks. The quick eyes see to that, while the mind may be at another thought."""
        await asyncio.sleep(0 if c["waits"] else max(0, c["when"] + SETTLES - time.time()))
        began, views = time.time(), []
        async with self.looking:
            try:
                views = (await self.arm.call_tool("sights", dict(at=c["at"]))).content
                ok, words = await asyncio.to_thread(judged, self.eyes, c["claim"], views)
            except Exception as no:
                ok, words, self.eyes = None, repr(no)[:100], Mind(EYES)
        self.note("look", claim=c["claim"], says=words, took=f"{time.time() - began:.1f} s")
        if not ok and len(views) > 1:  # kept, to see later who was right
            (kept := LOG.parent / "looks").mkdir(exist_ok=True)
            for what, im in zip(json.loads(views[0].text), views[1:]):
                (kept / f"{began:.0f}_{c['n']}_{what}.jpg").write_bytes(base64.b64decode(im.data))
        if c["waits"]:
            await self.arm.call_tool("answer", dict(n=c["n"], ok=ok, words=words))
        elif ok is False:
            self.tell(f"SURPRISE. This should have been so {time.time() - c['when']:.0f} s ago: {c['claim']} But a quick look then said: {words}. See for yourself whether that's right. If it is, put it right before the arm goes on.")

    async def think(self):
        """The part that never turns off: whenever there is news it is told all of that at once, and what it answers is the plan from then on."""
        if self.stay:  # the first thought takes longest, so it has that before somebody waits for it
            self.story.append(MORNING)
            await self.ask()
        while not self.over:
            try:
                await asyncio.wait_for(self.news.wait(), 6 * EVERY if self.now.startswith("wait(") else EVERY)
            except TimeoutError:
                if not self.now or not self.next:  # there it wants to see how that ends, and then it should be free at once
                    continue
            self.news.clear()
            if not self.heard or self.stopped or self.done:
                continue
            asked, at, so_far = time.time(), self.now, len(self.begun)
            self.show(what="asked", at=asked)
            if not (said := await self.ask(lambda said: self.plan(said, asked, at, so_far))):
                continue
            moves, instead = moves_in(said["next"])[:4], moves_in(said["else"])[:2]
            self.note("think", took=f"{time.time() - asked:.1f} s", see=said["see"], next=", then ".join(moves), instead=f"or else {', then '.join(instead)}" if instead else "", why=said["why"],
                      ok="" if said["ok"] else "STOP", done="DONE" if said["done"] else "", size=f"({self.mind.size // 1000}k)")
            if said["say"]:
                self.note("say", words=said["say"])
                self.story.insert(self.told, f"[{asked - self.began:.0f} s] You said: {said['say']}")  # for the next mind: the person may answer to that
                self.told += 1
                self.speak(said["say"])
            if said["learnt"]:
                self.note("learnt", line=said["learnt"])
                await self.arm.call_tool("learnt", dict(write=[said["learnt"]], strike=[]))
            if asked < self.valid and said["ok"]:  # something has gone another way since. It is being told that now
                continue
            await self.plan(said, asked, at, so_far)
            self.done = said["done"] and not self.now
            self.show(what="plan", at=time.time(), done=self.done)
            ideas = []
            for which, program in zip("ABCD", moves_in(said["imagine"])):
                self.note("idea", which=which, program=program.replace("\n", " / "))
                ideas.append((f"program {which}", program, self.written))
                self.keep(program)
            if ideas:
                self.dream(ideas, so_far)
            if self.done:
                self.tidying = asyncio.create_task(self.tidy(self.mind, self.programs, self.lines, self.spent))
                self.programs, self.lines, self.spent = [], [], []
                if self.stay:  # a new one, with room for the next job, that knows what was said so far
                    self.story, self.told = [line for line in self.story if re.match(r"\[\d+ s\] (The person|You) sa", line)], 0
                    self.mind = self.wake()
                    await self.ask()
            elif not self.now and not self.next:  # it waits for the person's answer, say, or for their hand to be gone. So it looks again, less and less often
                self.idle = min(2 * self.idle, 60)
                asyncio.get_running_loop().call_later(max(self.idle, 9 * bool(self.dreams)), self.news.set)  # what it imagines wakes it by itself
            else:
                self.idle = 1

    async def plan(self, said, asked, at, so_far):
        """The next moves of an answer. This comes twice: as soon as it has them, and once all of it is there. at, so_far: what the arm was at when the mind was asked, and how many moves it had begun."""
        if asked < self.valid:
            return
        moves, instead = moves_in(said["next"])[:4], moves_in(said["else"])[:2]
        self.keep(*moves, *instead)
        for move in [at, *self.begun[so_far:]]:  # the arm has gone on meanwhile, by the plan from before
            if moves[:1] == [move]:
                moves = moves[1:]
        self.next, self.instead = [(move, said["why"]) for move in moves], [(move, "") for move in instead]
        if not said["ok"] and at and self.now == at and not self.enough:
            self.note("stop", why=said["see"])
            self.enough = True
            await self.arm.call_tool("enough", {})
        self.play_on()

    def play_on(self):
        """The copy goes on with the rest of the plan, while the arm is still at the first step of it."""
        if (plan := (len(self.begun), *(move for move, _ in self.next))) == self.played:
            return
        if self.playing:
            self.playing.cancel()
        self.played, self.playing = plan, asyncio.create_task(self.play(plan[1:], self.ahead)) if self.ahead and self.next else None

    async def play(self, moves, ahead):
        desk = await asyncio.shield(ahead)
        for k, move in enumerate(moves, 2):
            if not desk:
                return
            if move.startswith(LOOKS):
                continue
            came, words = await self.through(f"step {k} of the plan", move, desk | dict(defined=desk["defined"] | self.written), later=1)
            if "error" in came:
                return
            if "ended there" in came["said"] and move not in self.warned:
                self.warned.add(move)
                self.tell(f"The copy has played your plan on, from how things will be then. Step {k} goes wrong there, {move.splitlines()[-1]}:\n{words}\nThe arm isn't there yet, so there is time to do that another way.\nThe sheet of six pictures of that is among the first pictures.",
                          [types.SimpleNamespace(mime_type="image/jpeg", data=came["sheet"])])
            desk = None if "ended there" in came["said"] else came["after"]

    def keep(self, *programs):
        """What the mind has once defined stays, also if the arm never gets to that program. A move of the arm's own is only altered by change()."""
        self.written = self.written | {name: code for program in programs for name, code in definitions(program).items() if f"\n{name}(" not in f"\n{self.moves}"}

    async def through(self, which, program, desk, later=0, ahead=False):
        """Goes through a program in a copy of the desk. Returns what came of it, also in words."""
        began, film = time.time(), FILMS / f"{time.time_ns()}.webp"
        came = await asyncio.wrap_future(self.imagination.run(desk | dict(film=str(film)), program, later))
        words, shown = in_words(came), dict(film=film.name, lasts=came.get("took", 0)) if "error" not in came else {}
        if which:
            self.note("dream", which=which, **shown, took=f"{time.time() - began:.1f} s", there=f"{came.get('seconds')} s, {came.get('worked')} s of them at work", came=(line := " / ".join(words.splitlines()))[:700] + line[700:][-300:])
        if ahead and shown:
            self.note("ahead", **shown)
        return came, words

    async def foresee(self, move, desk, own):
        """What the arm has just begun. The copy is faster than the arm, so it may still help. Returns how things will be after that. own: the mind has written that program itself, so it hears of it if something goes wrong there."""
        came, words = await self.through("what the arm has just begun" * own, move, desk, ahead=True)
        if own and "error" not in came and any(trouble in words for trouble in ("tips over", "slips out", "ended there", "ran into")):
            self.tell(f"In your imagination this comes of what the arm has just begun:\n{words}\nThe sheet of six pictures of that is among the first pictures.", [types.SimpleNamespace(mime_type="image/jpeg", data=came["sheet"])])
        return None if "ended there" in came.get("said", "ended there") else came["after"]

    def dream(self, ideas, so_far):
        self.dreamt |= {program for _, program, _ in ideas}
        self.dreams.add(dream := asyncio.create_task(self.imagine(ideas, so_far)))
        dream.add_done_callback(self.dreams.discard)

    async def imagine(self, ideas, so_far):
        """Goes through programs in copies of the desk, while the arm goes on, and tells the mind how they would end. ideas: (what to call it, the program, what else is defined). so_far: how many moves
        the arm had begun when the mind was asked. It knows of no other, so they begin with how things are once that last one is over."""
        for program, run in self.doubts:  # it has other ideas now
            if program != self.now:
                run.cancel()
        began, last = time.time(), lambda move: move.splitlines()[-1]
        if (since := len(self.begun) - so_far) and since <= len(self.programs):
            belief, when = self.programs[-since][1], f"how things were as {last(self.begun[so_far])} began"
        elif self.ahead and (await asyncio.wait([ahead := self.ahead], timeout=5))[0] and (belief := ahead.result()):
            when = f"how things will be after {last(self.begun[-1])}"
        else:
            belief, when = json.loads((await self.arm.call_tool("belief", {})).content[0].text), "how things were then"

        async def one(which, program, known):
            desk = belief | dict(defined=belief["defined"] | known)
            return which, program, desk, *await self.through(which, program, desk)
        late, good = {asyncio.create_task(one(*idea)) for idea in ideas}, []
        while late:
            done, late = await asyncio.wait(late, return_when=asyncio.FIRST_COMPLETED)
            if late:  # the others are mostly there soon, and then it can choose
                more, late = await asyncio.wait(late, timeout=2)
                done |= more
            new = sorted((d.result() for d in done), key=lambda one: one[0])
            sheets = [types.SimpleNamespace(mime_type="image/jpeg", data=came["sheet"]) for _, _, _, came, _ in new if came.get("sheet")]
            self.tell(f"What you wanted to imagine {time.time() - began:.0f} s ago, beginning with {when}:\n" + "\n\n".join(f"{which}:\n{words}" for which, _, _, _, words in new)
                      + "\nThe sheets of six pictures of that are among the first pictures, in the same order." * bool(sheets), sheets)
            good += [one for one in new if "error" not in one[3] and "ended there" not in one[3]["said"]]
        if not good:
            return
        runs = [[self.imagination.run(shaken(desk, np.random.default_rng(k)), program, later=2) for k in range(SHAKEN)] for _, program, desk, _, _ in good]
        self.doubts = [(program, run) for (_, program, *_), three in zip(good, runs) for run in three]
        more = [await asyncio.gather(*map(asyncio.wrap_future, three), return_exceptions=True) for three in runs]
        sure = [f"{which}: {otherwise(came, some)}" for (which, _, _, came, _), three in zip(good, more) if (some := [m for m in three if isinstance(m, dict) and "ends" in m])]
        if sure:
            self.note("sure", took=f"{time.time() - began:.1f} s", came=" / ".join("\n".join(sure).splitlines())[:900])
            self.tell("And in more copies of the desk, each a little otherwise:\n" + "\n".join(sure), wakes="In one of them" in "".join(sure))

    async def ask(self, first=None):
        """Tells the mind all that is new, and what it is like now. Returns its answer, or None. first(answer): what to do as soon as its next moves are there, while the rest is still being written."""
        now, at, loop, early = time.time(), self.now, asyncio.get_running_loop(), []

        def hears(words):
            if first and not early and '"imagine":' in words and (said := answer_in(words.split('"imagine":')[0].rstrip(" ,\n") + "}")):
                early.append(asyncio.run_coroutine_threadsafe(first(said), loop))
        try:
            text, *pictures = (await self.arm.call_tool("glance", {})).content
            seen, sheets, self.sheets = json.loads(text.text), self.sheets, []
            if self.mind.shown > MOST:
                self.mind.end()
                self.mind = self.wake()
            new = self.story[self.told:] if self.mind.shown or not self.told else ["(You have been asleep. This is the whole story so far.)", *self.story]
            self.told = len(self.story)
            ahead = [move for move, _ in self.next]
            doing = f"the arm is at {at}, for {now - self.since:.0f} s. It says: {'; '.join(seen['said'][-3:]) or 'nothing yet'}." if at else f"the arm begins {ahead.pop(0)}." if ahead else "the arm does nothing. It waits for your move."
            doing += f" After that comes {', then '.join(ahead)}, unless you say something else." * bool(ahead)
            said = answer_in(await asyncio.to_thread(self.mind.ask, "\n".join(new or ["Nothing new."]) + f"\n\nNow, at {now - self.began:.0f} s, {doing}\nIn its jaws: {seen['holds'] or 'nothing'}\nWhat it believes lies on the desk:\n"
                                                     + seen["desk"] + f"\n\n{f'The first {len(sheets)} pictures are of that, the others are' if sheets else 'The pictures are'} from now.", [*sheets, *pictures], hears))
            for plan in early:
                await asyncio.wrap_future(plan)
        except Exception as no:
            self.note("lost", why=repr(no)[:200])
            self.mind.end()
            await asyncio.sleep(2)  # or, if that goes on, it would start one Claude after the other
            self.mind = self.wake()
            self.news.set()
            return
        if not said:
            self.tell("(That was no JSON.)")
        return said

    async def tidy(self, mind, programs, lines, spent):
        """After the job it goes through its notebook once more. What can be learnt from the job beyond that, learn.py sees to, while the arm may be at the next one."""
        try:
            notes = (await self.arm.call_tool("learnt", dict(write=[], strike=[]))).content[0].text
            said = answer_in(await asyncio.to_thread(mind.ask, TIDY.format(took=spent[-1][1] - spent[0][0] if spent else 0, times=went(spent), notes=notes or "(nothing yet)")))
            if said and (said["write"] or said["strike"]):
                notes = (await self.arm.call_tool("learnt", dict(write=said["write"], strike=said["strike"]))).content[0].text
                self.tell(f"(After that job you have put your notebook right. Now it says:\n{notes})")
                self.note("notes", strike=f"strikes {said['strike']}", write="".join(f"\n        + {line}" for line in said["write"]))
        except Exception as no:
            self.note("lost", why=repr(no)[:200])
        mind.end()
        if self.learns:
            (file := LOG.parent / "jobs" / f"{time.time():.0f}.json").parent.mkdir(exist_ok=True)
            file.write_text(json.dumps(dict(system=mind.system, story="\n".join(lines), programs=programs)), "utf-8")
            subprocess.Popen([sys.executable, str(HERE / "learn.py"), str(file), "--port", str(self.port)], stdin=subprocess.DEVNULL, stdout=open(file.with_suffix(".txt"), "w", encoding="utf-8"), stderr=subprocess.STDOUT)

    async def make(self, move, why):
        """One move, from its beginning to what came of it."""
        try:
            ast.parse(move)
        except SyntaxError as no:
            self.next, self.instead = [], []
            return self.tell(f"{move} isn't Python: {no}")
        self.now, self.since, self.enough = move, time.time(), False
        self.begun.append(move)
        belief = json.loads((await self.arm.call_tool("belief", {})).content[0].text)
        belief["defined"] |= self.written
        self.programs.append(begun := [move, belief, ""])
        self.note("move", move=move.replace("\n", " / "), why=why)
        self.tell(f"The arm begins {move}")
        own = len(move) > 60 and any(small in move for small in ("reach(", "jaws(", "stroke(")) or any(f"{name}(" in move for name in belief["defined"])
        self.ahead = ahead = None if move.startswith(LOOKS) else asyncio.create_task(self.foresee(move, belief, own and move not in self.dreamt))
        self.play_on()
        known, self.written = self.written, {}
        text, *own = (await self.arm.call_tool("act", dict(program=move, known=known))).content[:-1]  # the last one is of the desk, and it gets a newer one
        said = text.text
        broke = "something else is wanted" in said or "Somebody stopped" in said
        failed = any(words in said for words in ("The program ended there", "ran into something", "The next program first", "Lost the arm"))
        came, sheets = ("BROKEN OFF: " if broke else "FAILED: " if failed else "worked: ") + said[:6000], [*own]
        shown = f"\nThe {len(own)} pictures that it has taken come first." * bool(own)
        if not move.startswith(("see(", "name(")):
            text, *more = (await self.arm.call_tool("replay", {})).content
            shown, sheets = shown + "\nThe sheets of that: " * bool(more) + "; ".join(json.loads(text.text)), sheets + more
        if failed or broke:
            self.next, self.instead, self.valid = self.next if broke and self.enough else [] if broke else self.instead, [], time.time()  # the plan was for the case that it works
        if ahead and ahead.done() and (then := ahead.result()):  # nothing in a program of its own tells the list what it has pushed away, and a move like nudge() only guesses. But the copy knows
            now = json.loads((await self.arm.call_tool("belief", {})).content[0].text)["things"]
            rests = lambda t: [bool(t.get(k)) for k in ("stands", "open", "tipped", "inhand")]
            if pushed := {n: {k: t[k] for k in ("x", "y", "turn")} for n, t in then["things"].items() if n in now and (own or not now[n].get("whole", True)) and rests(t) == rests(now[n]) and np.hypot(t["x"] - now[n]["x"], t["y"] - now[n]["y"]) > 25}:
                await self.arm.call_tool("pushed", dict(things=pushed))
                came += "\nBy the copy of the desk it has pushed away " + ", ".join(f"number {n} to ({t['x']:.0f}, {t['y']:.0f})" for n, t in pushed.items()) + ". The list has that there now. See whether it's right."
        line = " / ".join(came.splitlines())
        begun[2] = line[:200] + line[200:][-300:]  # its end says why
        self.note("came", came=begun[2])
        self.spent.append((self.since, time.time(), move))
        self.now, self.ahead, took, self.since = "", None, time.time() - self.since, time.time()
        self.tell(f"{move} is over after {took:.0f} s. {came}{shown}", sheets)

    async def go(self, most=900):
        """The part that acts: one move after another, as planned."""
        if self.stay:
            self.speak("I'm listening.")
        self.show(what="begin", at=self.began)
        others = [asyncio.create_task(self.think()), asyncio.create_task(self.listen())]
        try:
            while not any(o.done() for o in others) and (self.stay or not self.done and time.time() - self.began < most):
                if self.next and not self.stopped:
                    (move, why), *self.next = self.next
                    await self.make(move, why)
                else:
                    await asyncio.sleep(.02)
            for o in others:
                if o.done():
                    o.result()  # says why
            if self.programs and not self.done:  # it is out of time. From such a job there is most to learn
                self.tidying = asyncio.create_task(self.tidy(self.mind, self.programs, self.lines, self.spent))
            if self.tidying:
                await self.tidying
        finally:
            self.over = True
            self.news.set()
            self.imagination.end()
            await asyncio.wait(others, timeout=5)
            for o in others:
                o.cancel()
        self.note("end", moves=len(self.begun), done=self.done)


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("order", nargs="?", default="")
    ap.add_argument("--stay", action="store_true", help="don't end when that is done: wait for what somebody says next")
    ap.add_argument("--known", default=KNOWN.read_text("utf-8").strip() if KNOWN.exists() else "", help="what else it should know about this desk, like where something stands in the arm's way. Else that is what calibration/desk.txt says")
    ap.add_argument("--aloud", action="store_true", help="say its answers, with Windows' voice")
    ap.add_argument("--port", type=int, default=8013)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--effort", default="low", help="how long it thinks: low, medium or high")
    ap.add_argument("--record", type=Path, help="a folder for each question to the mind, with its pictures and its answer")
    ap.add_argument("--learn", action="store_true", help="after a job, work on its moves in the background by what has happened in it, and try them in the copy of the desk")
    ap.add_argument("--since", type=float, help="time.time() from which on it answers for what somebody has said, if that was before it began")
    ap.add_argument("--most", type=float, default=900, help="s after which it ends in any case, unless it stays")
    args = ap.parse_args()
    async with Client(f"http://127.0.0.1:{args.port}/mcp", read_timeout_seconds=600) as arm:
        moves = (await arm.call_tool("moves", {})).content[0].text
        notes = (await arm.call_tool("learnt", dict(write=[], strike=[]))).content[0].text
        system = BRAIN.replace("MOVES", moves).replace("KNOWN", args.known).replace("NOTEBOOK", notes or "(still empty)")
        FILMS.mkdir(parents=True, exist_ok=True)
        for old in sorted(FILMS.glob("*.webp"))[:-MANY]:
            old.unlink()
        if args.record:
            args.record.mkdir(parents=True, exist_ok=True)
            (args.record / f"{time.time():.0f}_system.txt").write_text(system, "utf-8")
        brain = Brain(arm, lambda: Mind(system, args.model, args.effort, args.record and args.record / f"{time.time():.0f}.jsonl"), args.stay, voice() if args.aloud else None, args.port, moves, args.learn, args.since)
        if args.order:
            await arm.call_tool("order", dict(words=args.order))  # that also ends an old stop
        await brain.go(args.most)


if __name__ == "__main__":
    asyncio.run(main())
