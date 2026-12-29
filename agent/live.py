"""The arm's page: what somebody tells it to do and what it answers, how it goes about that, the pictures, and the buttons. server.py
starts this by itself. On its own it can run before and after that too.

    uv run agent/live.py                          then open http://localhost:8020
    curl -d "The h was off" localhost:8020/note   puts a line of yours on the page, for whoever drives the arm
    curl -o now.jpg localhost:8020/high.jpg       the newest picture of a webcam, high or low: only one program at a time can open those

What it shows comes from tell.py, inside the server, and Stop and the green button go back there. An order is for brain.py, which this starts if it
isn't at the arm yet, and what that sees and chooses comes from there. A text to type goes to the server's own tool `run`, like a program of
Claude's. The pictures go to nobody but this computer.
"""
import argparse
import ast
import asyncio
import contextlib
import json
import mimetypes
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from itertools import count
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # or numpy sets 700 MB aside
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import HTTPConnection  # noqa: E402
from starlette.responses import PlainTextResponse, Response  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import dreams  # noqa: E402
import overlay  # noqa: E402

HERE = Path(__file__).parent
PORT = int(os.environ.get("LIVE_PORT", 8020))
TOLD = PORT + 1  # where tell.py says what the arm is doing
LATE, GONE = 1.5, 5  # s without a word from the server: then Stop may not work, and then it isn't running any more
WAKES = 20  # s that brain.py has to get to the arm, before it is started once more
LENT = 60  # s after its last word that a webcam it used stays free for it
LOG, BEFORE = HERE / "logs" / "brain.jsonl", 800  # what brain.py writes down, and how many lines of that the page has from before it was started
DREAMS = HERE / "logs" / "dreams"  # what went on in the copies of the desk, see dreams.py
WEBCAMS = {  # a part of Windows' name for it, what to ask it for, and how to make JPEGs of that
    "high": ("USB Video Device", ["-vcodec", "mjpeg"], ["-c", "copy", "-bsf:v", "mjpeg2jpeg"]),
    "low": ("LifeCam", ["-pixel_format", "yuyv422"], ["-q:v", "4"]),
}
HALT = re.compile(r"\W*((please|no|wait)\W+)*(stop|halt|freeze)\b", re.I)
OLD = json.dumps(dict(brain=None))  # the page as it is without brain.py
MOVES = "about|again|feel|give|jaws|job|keep|move|pick|place|policy|practice|push|put|sink|stroke|take|twist|watch|write"  # server.py's lines begin with these
NUMBERS = [  # what a program of Claude's prints, for somebody who doesn't think in pixels
    (r"np\.float64\((.*?)\)", r"\1"),
    (r"-?\d+\.\d\d+", lambda m: f"{float(m[0]):.0f}"),
    (r"\{'x': (-?\d+), 'y': (-?)(\d+), 'long': (\d+), 'wide': (\d+), 'high': (-?\d+)[^}]*\}",
     lambda m: f"{m[1]} mm ahead of the arm, {m[3]} mm to its {'right' if m[2] else 'left'}, {m[4]} x {m[5]} mm, {m[6]} mm tall"),
    (r"(at|away from) the \(\d+, \d+\)", r"\1 the marked place"),
    (r"^(.*?):? ?\[\]$", lambda m: f"no {m[1]}" if m[1] else "not found"),
    (r"^\{\}$", ""),
    (r"^([^\d\[]*?):? ?\[\(\d+, \d+\)\]", lambda m: f"{m[1]} found".strip()),
    (r"(?<![\[,]) \(\d+, \d+\)", ""),
    (r"(left|right) of the [^,;.\n]+", lambda m: f"{m[0]} (the arm's {m[1]}, so {dict(left='right', right='left')[m[1]]} in the picture)"),
]
SHORT = [  # what server.py and typist.py say, as short as the page wants it. Nothing at all where the state says it already
    (r"write: (show it where|.*click where this should go|typing now|that's all of them).*|watch: .*press Done|job: all 0 .*", ""),
    (r"write: got (the space bar|.).*", r"shown \1"),
    (r"Somebody stopped the arm.*", "somebody stopped it"),
    (r"(Line \d+: )?(I can't see any .*? within reach)\. This lies there: .*", r"\2"),
    (r"called: that is the (.*) from now on", r"from now on that is the \1"),
    (r"keep: it knows (\w+) from now on: (.*)", r"for next time, to Haiku: \1, a new move. \2"),
    (r"about: it remembers the (.*?): (.*)", r"for next time, to Opus: about the \1: \2"),
    (r"take: holding the .* where it is (about \d+ mm wide). It has held (.*) times so far",
     r"holding it where it is \1. The code remembers this grip: \2 have held so far"),
    (r"jaws: (.*) It has held (.*) times so far", r"\1 The code remembers this grip: \2 have held so far"),
    (r"feel: nothing was in its way", "it got there without touching anything"),
    (r"job: all \d+ are so already.*", "checked in a new picture, all right: nothing left to move"),
    (r"job: all \d+ are so.*", "checked in a new picture, all right"),
    (r"move: in a new picture (.*) lies ", r"checked in a new picture: \1 lies "),
    (r"(.*)\. The (program ended there|next program first).*", r"\1"),
    (r"(Line \d+: )?(RuntimeError|ValueError)\('(.*)'\)", r"\1\3"),
    (rf"(Line \d+: )?({MOVES}): ", r"\1"),
    (r"let go of it .*?(, turned|, but|$)", r"let go of it\1"),
]
ELSE = "It goes on below, with what you said next."
SAYS = [  # and what the last line of a program comes to, for somebody who asked for it in words. Nothing if that only tells of one step, and went well
    (r"(take|put|sink|jaws|feel|stroke|twist|pick|place|push|move|job):(?!.*(nothing|early|stuck|stopped)).*|feel: nothing.*", ""),
    (r"The desk now:.*", "Done"),
    (r"The watching ended there.*", "It has stopped watching over that, because you want something else"),
    (r"The program ended there, because somebody wants.*", ELSE),
    (r"(Line \d+: )?(I can't see any .*? within reach)\. This lies there: .*", r"\2"),
    (r"(Line \d+: )?(.*)\. The (program ended there|next program first).*", r"\2"),
    (r"(.*)\. It tries again soon", r"\1"),
    (rf"({MOVES}): ", ""),
]
WRONG = re.compile("Trying again|Another way|tries again soon|ended there(?!, because somebody wants)|Somebody stopped|next program first|"
                   "nobody took|was stuck|Lost the arm")
CALLS = dict(  # what a program can call, in words. {0}: the first thing that it is about
    move="put {0} {1} {2}", take="take {0}", put="put it {0} {1}", give="hand you {0}", practice="find out which grips hold {0}", find="look for {0}",
    outline="measure {0}", lies="look whether {0} lies {1} {2}", changed="wait until somebody changes something", keep="keep a new move for later",
    about="write down something about {0}", called="take what lies at a marked place for {0}", moved="say who moved {0}", pick="pick something up", place="put it down", push="push something", grab="take hold of something", drop="let go",
    reach="go somewhere over the desk", sink="go down", feel="feel its way somewhere", stroke="go along a line", twist="turn what it holds",
    jaws="open or shut the jaws", snap="take a picture for Opus", look="look at the desk", write="type a text",
    # brain.py's short moves
    see="look at the desk", closely="look closely at {0}", name="correct its list of things", wait="wait a moment", hold="pick up {0}", lay="put it down", into="drop it into {0}", stand="stand {0} up",
    tilt="tilt it a little", let_go="let go of it", nudge="push {0} a little", pull="pull {0} nearer", topple="knock {0} over", pour="pour out {0}")


def names():
    """What Windows calls the webcams, in the order of OpenCV's numbers for them."""
    known = subprocess.run(["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "none"], capture_output=True).stderr.decode("utf-8", "replace")
    return re.findall(r'"(.+)" \((?!audio)', known)


class Webcam:
    """Its newest picture, as a JPEG. ffmpeg opens it by its name, since the numbers OpenCV goes by change."""

    def __init__(self, name, ask, make, borrowed):
        """borrowed(): the number of the one that the arm uses itself, or None. Without a name this opens none."""
        self.name, self.ask, self.make, self.borrowed = name, ask, make, borrowed
        self.frame, self.n, self.at, self.wrong, self.ffmpeg, self.keys = b"", 0, 0, "is being opened" if name else "isn't used", None, None
        self.number, self.lent = None, not name  # then the page shows the arm's own picture in its place
        if name:
            threading.Thread(target=self.run, daemon=True).start()

    def source(self):
        if Path(self.name).is_file():  # a picture in its place, to try the page without a webcam
            return ["-loop", "1", "-re", "-framerate", "15", "-i", self.name, "-q:v", "4"]
        for self.number, name in enumerate(names()):
            if self.name in name:
                return ["-f", "dshow", *self.ask, "-video_size", "1280x720", "-framerate", "15", "-rtbufsize", "30M", "-i", f"video={name}", *self.make]
        self.number = None

    def run(self):
        while True:
            source = None if self.lent else self.source()
            self.lent = self.number is not None and self.number == self.borrowed()
            if source and not self.lent:
                self.at = time.monotonic()
                self.ffmpeg = subprocess.Popen(["ffmpeg", "-loglevel", "quiet", "-threads", "1", *source, "-threads", "1", "-f", "mpjpeg", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
                self.film(self.ffmpeg.stdout)
                self.ffmpeg.kill()
            self.wrong = "is the arm's now" if self.lent else "gives no picture. Does another program have it open?" if source else "isn't plugged in"
            time.sleep(2)

    def film(self, out):
        for line in iter(out.readline, b""):
            if line.lower().startswith(b"content-length"):
                out.readline()
                frame = out.read(int(line.split(b":")[1]))
                self.frame, self.n, self.at, self.wrong = frame, self.n + 1, time.monotonic(), ""

    def check(self):
        """One that was unplugged can leave ffmpeg waiting for it for ever."""
        late = time.monotonic() - self.at
        if late > 2 and not self.wrong:
            self.wrong = "has stopped sending pictures"
        if self.ffmpeg and (late > 6 or self.number is not None and self.number == self.borrowed()):
            self.ffmpeg.kill()

    def outline(self):
        """Keeps up with where the keyboard is in the picture. An arm in front of it for a while doesn't matter."""
        missed = 0
        while True:
            time.sleep(1 if self.wrong else 3 if self.keys else 15 * min(1, missed))
            if self.wrong:
                continue
            now = overlay.find(cv2.imdecode(np.frombuffer(self.frame, np.uint8), cv2.IMREAD_COLOR), self.keys)
            missed = 0 if now else missed + 1
            if now or missed > 5:
                self.keys = now


def wanted(t):
    """The key that typist.py goes for next."""
    good = len(os.path.commonprefix([t["there"], t["text"]]))
    if t["there"] == t["text"]:
        return None
    c = t["text"][good] if good == len(t["there"]) else "\b"
    return "shift" if (c in t["signs"]) != bool(t["shift"]) else t["signs"].get(c, c)


def went(was, now):
    """The keys that went down between those two."""
    a, b = was["there"], now["there"]
    same = len(os.path.commonprefix([a, b]))
    keys = ["\b"] * (len(a) - same) + [now["signs"].get(c, c) for c in b[same:]]
    return keys or ["shift"] * (was["shift"] != now["shift"])


def call(key):
    return {" ": "space", "\b": "Backspace", "\n": "Enter", "\t": "Tab", "shift": "Shift"}.get(key, key.upper() if key.isalnum() else f"“{key}”")


def moved(d, m):
    """How the map moved by d (mm), for somebody who sits at the keyboard."""
    across, down = (d[:2] @ m[:2, i] / np.linalg.norm(m[:2, i]) for i in (1, 2))
    ways = (across, "right", "left"), (down, "nearer", "farther"), (d[2], "higher", "lower")
    return ", ".join(f"{abs(v):.1f} mm {more if v > 0 else less}" for v, more, less in ways if abs(v) > .15) or "less than 0.2 mm"


def short(line, by=SHORT):
    for long, brief in NUMBERS:
        line = re.sub(long, brief, line)
    for long, brief in by:
        line = re.sub("^" + long, brief, line, flags=re.S)
    return line


def sentence(line):
    return line[:1].upper() + line[1:] + "." * (line[-1:].isalnum() or line[-1:] == ")")


def outcome(said, facts, holds):
    """What a program came to, as an answer: all that it has seen to, whether that was checked, and how it ended. holds: whether the arm still has something in its jaws."""
    lines = [line for line in said.splitlines() if not line.startswith(("There is a hand", "It stopped on the way"))] or ["The desk now:"]
    moved = {m[1]: short(f"{m[1]} {m[2]}") for m in re.finditer("^move: in a new picture the (.*?) lies (.*)", said, re.M)
             if f"holding the {m[1]} " not in said[m.end():]  # not where it only was for a while
             and not any(fact.startswith(f"{m[1]} ") for fact, _ in facts)}  # that is where it lies in the end
    so, unsure = [*moved.values(), *(fact for fact, so in facts if so and "its own" not in fact)], [fact for fact, so in facts if so is None]
    done, end, all_so = "Done, and checked in a new picture", short(lines[-1], SAYS), re.search("^job: all ", said, re.M)
    if all_so and not re.search("^(take|put|jaws): ", said, re.M):
        done = "That was so already, so nothing has moved"
    if lines[-1].startswith("Somebody stopped the arm"):
        took = re.findall("^(?:take|pick|jaws): holding (the .*?|something) (?:where|about)", said, re.M)
        end, unsure = f"Stopped, with {(took or ['something'])[-1] if holds else 'nothing'} in its jaws", []
    unchecked = ("Nobody" if end else "It did all the steps, but nobody") + " has checked whether that worked"
    parts = [unsure and f"{unchecked}: {', '.join(unsure)}", so and f"{done}: {', '.join(dict.fromkeys(so))}", end]
    if not any(parts):
        parts = [done if all_so else unchecked]
    return " ".join(sentence(part) for part in parts if part)


def plain(program, moves, called={}):
    """What a program does, in words: its calls one after the other, and of a function what that says of itself. moves: {name: that} of those that it has
    learnt. called: {number: name} of what lies on the desk. The page has the program itself too, since this goes by a rule and can miss something."""
    try:
        steps = ast.parse(program).body
    except SyntaxError:
        return program
    moves = moves | {f.name: ast.get_docstring(f) or "" for f in steps if isinstance(f, ast.FunctionDef)}

    def thing(arg):
        if isinstance(arg, ast.List):
            return " and ".join(map(thing, arg.elts))
        if isinstance(arg, ast.Constant) and arg.value in called:
            return called[arg.value]
        if not isinstance(arg, ast.Constant):
            return "a free place" if "room(" in ast.unparse(arg) else "a marked place" if isinstance(arg, ast.Tuple) else "something"
        bare = re.fullmatch(r"(every|all) .*|everything|on|at|behind|(far )?(left|right) of|in front of|next to|away from|.*\d", str(arg.value))
        return f"{'' if bare else 'the '}{arg.value}"

    def words(call):
        if call.func.id == "see" and call.args:
            return "look closer"
        if call.func.id == "job":
            facts = [short(CALLS["move"].format(*map(thing, fact.elts))) if len(getattr(fact, "elts", ())) > 2 else "see to something" for fact in call.args]
            keep = [f", and keep it so for {ast.unparse(k.value)} min" for k in call.keywords if k.arg == "keep"]
            return " and ".join(facts or ["put down what it still holds"]) + "".join(keep)
        if call.func.id == "back":
            ago = [f"everything back to where it was {ast.unparse(k.value)} min ago" for k in call.keywords]
            return "put " + (ago or [f"{thing(arg)} back where it was" for arg in call.args] or ["back what it has moved last"])[0]
        if call.func.id in moves:
            does = re.split(r"(?<=[\w)])\.(?: |$)|\n", moves[call.func.id])[0]
            return ast.get_source_segment(program, call) + f": {does[:1].lower()}{does[1:]}" * bool(does)
        return short(CALLS[call.func.id].format(*map(thing, call.args), *["something"] * 3))
    calls = [n for step in steps if not isinstance(step, ast.FunctionDef) for n in ast.walk(step)
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") in {"job", "back", *moves, *CALLS}]
    said = [*dict.fromkeys(map(words, sorted(calls, key=lambda n: (n.lineno, n.col_offset))))]
    return ("; then " if any(": " in words for words in said) else ", then ").join(said[:4]) + ", and more" * (len(said) > 4) or program.strip().split("\n")[-1]


BRIEF = dict(  # what a program of brain.py's can call, for somebody who looks on. {0}: what it is about
    see="look", closely="look closely at {0}", hold="pick up {0}", lay="put it down", into="drop it into the cup", stand="stand {0} up", tilt="tilt it", let_go="let go of it", put="move {0}",
    nudge="push {0} a little", pull="pull {0} closer", topple="knock {0} over", pour="pour out {0}", aside="clear {0} away")
QUIET = set("name print code keep change shape about those numbered room nearer fingertips".split())  # only its own bookkeeping
RGB = "red green blue yellow purple orange white black pink grey teal".split()
SMALL = set("reach jaws stroke feel sink twist column wait".split())  # the parts that a move is made of
MOMENTS = [  # what happens in a copy of the desk, as short as fits under a small picture
    (r"the jaws have (.*)", r"holds \1"),
    (r"they have let go of (.*?)(,.*|\. .*|$)", r"lets go of \1"),
    (r"(.*?) slips out of the jaws.*", r"\1 slips out"),
    (r"(.*?) tips over.*", r"\1 tips over"),
    (r"(.*?) is pushed by .*finger.*", r"pushes \1"),
    (r"(.*?) is pushed by .*", ""),
]


def called(desk):
    """What to call each thing on brain.py's list, in short, without the number that it has there: "the cup" for a clear plastic cup, and "a domino" if there are several."""
    names = [name for _, name, _ in desk]
    return {n: f"{'the' if names.count(name) == 1 else 'a'} {(name or 'thing').split()[-1]}" for n, name, _ in desk}


def many(kind):
    return re.sub("(o|s|x|ch|sh)$", r"\1e", kind) + "s"


def about(arg, called):
    """Which thing an argument means, as called() has them."""
    if isinstance(arg, ast.Constant):
        return called.get(arg.value, "it")
    kinds = [n.args[0].value for n in ast.walk(arg) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "those" and n.args and isinstance(n.args[0], ast.Constant)]
    return next((name for name in called.values() if kinds and name.split()[-1] == str(kinds[0]).split()[-1]), f"the {kinds[0]}" if kinds else "it")


def made_in(tree):
    """{name: its code} of the functions that a program defines."""
    return {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}


def brief(program, called, known={}):
    """What a program of brain.py's does, in a few words. "" if it only sees to its own notes. known: the functions that others have defined before it, as made_in() has them."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return "try something"
    made = known | made_in(tree)
    said, small = steps_of([step for step in tree.body if not isinstance(step, ast.FunctionDef)], called, made)
    if len(said) > 1:
        said = [one for one in said if one != "look"]  # it nearly always looks at the end
    return re.sub(r"\b(pick|pour) (up|out) it\b", r"\1 it \2", ", then ".join(said[:2])) or ("try something new" if small else "")


def acts(function, made, seen=()):
    """Does it move the arm, or only work something out?"""
    calls, seen = {n.func.id for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)} - QUIET, {*seen, function.name}
    return bool(calls & (BRIEF.keys() | SMALL)) or any(acts(made[name], made, seen) if name in made else (HERE / "moves" / f"{name}.py").exists() for name in calls - seen)


def steps_of(body, called, made, deep=False):
    """The steps of some lines of code, each once and in words, and whether there are parts of moves among them. deep: these are the lines of a function."""
    said, small, inside = [], False, lambda arg: made.get(getattr(arg, "id", ""), arg)
    calls = [n for step in body for n in ast.walk(step) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    kinds = {n.args[0].value for n in calls if n.func.id == "those" and n.args and isinstance(n.args[0], ast.Constant)}
    other = next((name for name in called.values() if len(kinds) == 1 and name.split()[-1] == str([*kinds][0]).split()[-1]), "it")  # it only speaks of these
    for call in sorted(calls, key=lambda n: (n.lineno, n.col_offset)):
        name, what = call.func.id, about(call.args[0], called) if call.args else "it"
        what = other if what == "it" else what
        how = {k.arg: k.value.value for k in call.keywords if k.arg and isinstance(k.value, ast.Constant)}
        if name == "until" and len(call.args) > 1:  # one after the other
            each = [n.func.id for n in ast.walk(inside(call.args[1])) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
            each = [one for one in each if one in BRIEF and one != "see"] or [one for one in each if one in made]
            what = about(inside(call.args[0]), called)
            what = f"all the {many(what.split()[-1])}" if what.startswith("a ") else what if what != "it" else "one after the other"
            said += [BRIEF.get(one, one.replace("_", " ") + " {0}").format(what) for one in each[:1]] + [f"put {'them' if what.startswith('all') else 'it'} into the cup"] * ("into" in each[1:])
            break
        if name in BRIEF:
            said.append(BRIEF[name].format(what) + f", its {how.get('up')} up" * ("up" in how))
        elif name in SMALL:
            small = True
        elif not deep and (acts(made[name], made) if name in made else name not in QUIET and (HERE / "moves" / f"{name}.py").exists()):
            own, words, kind = made.get(name), re.sub(r"_?\d+$", "", name).replace("_", " "), what.split()[-1]  # a helper's functions end in its number
            if own and (says := ast.get_docstring(own)):
                words = re.split(r"[.:\n]", says)[0]
            elif own and what == "it" and (steps := steps_of(own.body, called, made, deep=True)[0]):
                words = ", then ".join(steps[:2])
            else:
                words = re.sub(rf"\b{kind}\b", what, words) if kind in words.split() else words if what == "it" else f"{words}{':' * (' ' in words)} {what}"
            said.append(words + "".join(f", {'not ' * (v is False)}{k}{'' if isinstance(v, bool) else f' {v}'}" for k, v in how.items() if k.isalpha() and len(k) > 2))  # that is what tells several ways to do the same apart
    return [*dict.fromkeys(said)], small


def kind_of(program):
    """Whether a program is one of the moves that it has learnt, or one that it has only just made up."""
    names = {n.func.id for n in ast.walk(ast.parse(program)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)} if parses(program) else set()
    return "new" if re.search(r"^def \w+\(", program, re.M) or names & SMALL else "learnt" if any((HERE / "moves" / f"{name}.py").exists() for name in names) else ""


def parses(program):
    try:
        ast.parse(program)
        return True
    except SyntaxError:
        return False


def lines_of(program):
    """A program as it was before brain.py's log put all its lines into one, with " / " between them. But that also stands where it divides."""
    text, *rest = program.split(" / ")
    for piece, after in zip(rest, [*rest[1:], ""]):
        begins = re.match(r"(def|for|if|while|with|try|import|from|raise|assert|del|pass)\b|[\w.\[\]'\"]+\(|[^=(]+ [-+*/]?= ", piece) and (piece.endswith(":") or not after.startswith(" "))
        text += ("\n" if piece.startswith(" ") or re.match(r"(except|elif|else|finally)\b", piece) or begins and parses(text) else " / ") + piece
    return text


def reason(came):
    """Why one of brain.py's moves didn't work, in as few words as that takes."""
    last = re.sub(r"^Line [\d?]+(, line \d+ of [^:]*)?: ", "", came.split(" / ")[-1])
    if "out of reach" in last or "it can't get to" in last:
        return "that is out of its reach"
    if re.match("(?!Runtime)[A-Z][a-z]+Error", last):
        return "a slip in the program"
    last = re.sub(r"""^(\w+\(["'])?(\w+: )?""", "", last).replace("what lies at", "it at").removesuffix("')").removesuffix('")')
    last = re.sub(r" at \([^)]*\), so near", " so near", last)
    return re.split(r"\. | at \(|: lay\(|, (?:so|or|and)\b|[\"']\)", last)[0]


def practised(line):
    """What learn.py is at, in words."""
    if m := re.match(r"(?:(\w+)\(\)) is in use from now on", line):
        return f"has learnt “{m[1].replace('_', ' ')}”: from now on it can do that"
    if m := re.match(r"(\w+): (?:goes through its trial on )?(\d+) of (\d+) imagined desks", line):
        return f"practises “{m[1].replace('_', ' ')}”: works on {m[2]} of {m[3]} imagined desks"
    if m := re.match(r"has imagined (\d+) ways", line):
        return f"tries {m[1]} other ways in its imagination"


def verdict(came):
    """How a program went in brain.py's imagination, as (a line, whether that is bad): what went wrong there last, or else what has become of the thing that it moved last."""
    lines = [re.sub(r"^([\d.]+ s|It said): ", "", line) for line in came.split(" / ")]
    if wrong := [line for line in lines if re.search(r"slips out|ran into|ended there|^Line \d+: ", line)]:
        return reason(wrong[-1]), True
    moved = re.findall(r"[\d.]+ s: (?:the jaws have |they have let go of )?(.*?\d)\b", came)
    if not moved:
        return "nothing has moved" if came.startswith("At the end:") else "it couldn't imagine that", False
    end = re.search(rf" / {re.escape(moved[-1])}: ([^,/]*)", came)  # a long one is cut off before that
    return f"{moved[-1]} {end[1] if end else 'has moved'}" + ", after it tipped over" * ("tips over" in came), False


def ended(line):
    """How one of brain.py's moves went, by its note of that: (worked, failed, stopped or broken, why in a few words, all that came back)."""
    how, _, came = line.partition(": ")
    how = "worked" if how == "worked" else "stopped" if "Somebody stopped" in came else "failed" if how == "FAILED" else "broken"
    return how, dict(worked="", stopped="somebody stopped it").get(how, reason(came)), came


def as_called(names):
    """A function that says "the cup" for "clear plastic cup 1" in a text, or "a domino" if there are several of the kind among those names."""
    kinds = {name: (name.split()[-2:-1] or [name])[0] for name in names}
    found = re.compile("|".join(map(re.escape, sorted(names, key=len, reverse=True))) or "$^")
    return lambda said: re.sub(r"\ba(?= [aeiou])", "an", found.sub(lambda m: f"{'a' if [*kinds.values()].count(kinds[m[0]]) > 1 else 'the'} {kinds[m[0]]}", said))


def came_in(line):
    """What has come of a program in a copy of the desk, out of brain.py's note of that: as dreams.py has it."""
    story, end, rest = line.partition("At the end: / ")
    ends, _, said = rest.partition("It said: ")
    return end and dict(story=[s for s in story.split(" / ") if s], ends=[s for s in ends.split(" / ") if re.match(r"[a-z][\w ]* \d+: ", s)], said=said.replace(" / ", "\n"))


def came_to(over, called):
    """What has come of a program in a copy of the desk (see dreams.py), as (in a few words, "no" if something went wrong or "unsure" if one can't say)."""
    if not over:
        return "it couldn't imagine that", "unsure"
    note, bad = verdict(" / ".join([*over["story"], "At the end:", *over["ends"], *over["said"].splitlines()]))
    late = "something else is wanted" in note  # nobody wants that in there: it has only looked for as long as a copy may
    if bad and not late:
        return re.sub(r"\bnumber \d+\b", "it", called(note)), "no"
    ends, story = dict(line.split(": ", 1) for line in over["ends"]), "\n".join(over["story"])
    did = [name for name in ends if re.search(rf"(the jaws have {name}|: {name} tips over)$", re.sub(r"( tips over).*", r"\1", story), re.M)] or [name for name in ends if re.search(rf": {name} is pushed", story)]
    kinds = {}
    for name in did:
        how = re.split(r", | at \(", ends[name])[0].replace("in the jaws", "is in the jaws").replace("is is", "is")
        how = (how if "cup" in name else how.replace(" upside down", "")) + " on the desk" * (how == "lies")  # which end of a block is up nobody cares
        kinds.setdefault((re.search(r"(\w+) \d+$", name)[1], re.sub("number .*", "another", called(how))), []).append(name)
    told = [called(names[0]) + " " + how if len(names) == 1 else f"{len(names)} {many(kind)} " + re.sub("^is", "are", re.sub("^(stand|lie)s", r"\1", how)) for (kind, how), names in kinds.items()]
    return " and ".join(told[:2]) + ", and it wasn't through after a minute" * late or "nothing on the desk has moved", "" if told else "unsure"


def part(layer, program="", says="", got=None):
    """What a layer got (in short and in full) and comes up with, words or a program, and for a program then what the server does and what came back.
    program: one that is there already. says: what that does, in words."""
    now = time.time()
    return dict(layer=layer, got=got, gives=None, thinks=False, text="", code=program, says=says, came=None, began=now, ended=now if program else None,
                facts=[], steps=[], then="", rows=[], over=None)


class Stream:
    """What Opus thinks: an entry for each thought, for each round of a helper, and for each look of the quick checker, made of the lines of brain.py's log. What comes of it goes into the same
    entry later. The page has them one below the other, and page/thoughts.js draws them."""

    def __init__(self, does, worded, spoken, dream):
        """does(program): in words what that does, worded(text), spoken(thought): these in everyday words, all as Story has them. dream(program, when, which): what a copy of the desk made of it, see dreams.py."""
        self.does, self.worded, self.spoken, self.dream, self.all, self.ids, self.move, self.waits = does, worded, spoken, dream, [], count(1), None, []  # waits: a move can begin before the thought is noted that wants it

    def add(self, kind, at, **what):
        entry = dict(id=next(self.ids), kind=kind, at=at, **what)
        self.all = [*self.all[-500:], entry]
        return self.touch(entry)

    def touch(self, entry, **more):
        entry |= more | dict(n=next(self.ids))  # the pages have to hear of it
        return entry

    def last(self, *kinds, so=lambda e: True):
        return next((e for e in reversed(self.all) if e["kind"] in kinds and so(e)), None)

    def thinks(self, at, who=0):
        """The entry that a thought goes into, from when it begins. who: a helper's number, or 0 for the one that has the arm."""
        now = self.last("thought", "help", so=lambda e: e["who"] == who)
        if now and now["took"] is None:
            return now
        return self.add("help" if who else "thought", at, who=who, took=None, sees="", thought="", does=[], code="", other="", why="", why_raw="", stops=False, says="", learnt="", list="", helps=[], ways=[], came=[], good="", job="")

    def begins(self, move):
        """A move of the arm: that came of the thought which wanted it like that."""
        wants = [e for e in self.all[-60:] if e["kind"] == "thought" and e["took"] is not None]
        of = next((e for e in reversed(wants) if e["why_raw"] == move["why_raw"]), wants[-1] if wants and not move["why_raw"] else None)
        for e in [of, self.last("help", so=lambda e: e["good"] and re.match(r"\w+", e["good"])[0] in move["code"])]:  # and if it calls what a helper has found, of that
            if e:
                self.touch(e)["came"].append(move)
        if not of:
            self.waits.append(move)

    def ends(self, at, how, **more):
        """The arm is through with its move."""
        self.move |= dict(ended=at, how=how, **more)
        for entry in self.all[-80:]:
            if self.move in entry.get("came", ()):
                self.touch(entry)

    def note(self, e):
        what, at, who, took = e["what"], e["at"], e.get("helper") or 0, float((e.get("took") or "0").split()[0])
        if what in ("begin", "move", "end") and self.move and not self.move["ended"]:  # nobody has said how that one went
            self.ends(at, "unsure")
        if what in ("asked", "helps"):
            self.touch(self.thinks(at, who), at=at, **dict(job=self.worded(e["job"])) if what == "helps" else {})
        elif what == "thinks":  # its last words can get here after the answer
            if (now := self.last("thought", "help", so=lambda e: e["who"] == who)) and now["took"] is None:
                self.touch(now, thought=self.spoken(e["thought"].strip()))
        elif what in ("think", "help"):
            now = self.thinks(at - took, who or (what == "help"))
            moves = [move for move in e["next"].split(", then ") if move] if what == "think" else []
            self.touch(now, took=min(took, at - now["at"]) if what == "help" else took, sees=self.worded(e["see"]), thought=self.spoken(e.get("thought", "").strip()), why=self.worded(e["why"]), why_raw=e["why"])
            if what == "help":
                order = (self.last("heard") or dict(id=0))["id"]
                last = self.last("help", so=lambda other: other["who"] == now["who"] and other is not now and other["id"] > order and other["job"] == self.worded(e["job"]))
                self.touch(now, job=self.worded(e["job"]), good=e["good"], does=[self.does(e["good"])] if e["good"] else [], tries=e["tries"], round=last["round"] + 1 if last else 1)
            else:
                self.touch(now, does=[*dict.fromkeys(filter(None, map(self.does, moves)))], code="\n\n".join(moves), other=self.does(e["instead"].removeprefix("or else ")), stops=bool(e["ok"]),
                           done=bool(e["done"]), helps=[*map(self.worded, e.get("helps", []))])
                for move in self.waits:
                    if move["why_raw"] == e["why"]:
                        now["came"].append(move)
                self.waits = []
        elif what == "idea" and (now := self.last("thought", so=lambda e: e["took"] is not None)):
            code = lines_of(e["program"])
            self.touch(now)["ways"].append(dict(which=e["which"], does=self.does(code), code=code, how="", note="", sure=""))
        elif what == "dream" and (m := re.match(r"(?:program|a helper's way) (\w)$", e["which"])):
            over, code = came_in(e["came"]), lines_of(e.get("program", ""))
            seen = self.dream(code, at, e["which"])
            note, how = came_to(over, as_called([end.split(": ")[0] for end in over["ends"]] if over else []))
            if seen.get("over"):  # that has all of it, and the note only the beginning and the end
                note, how = seen["note"], seen["how"]
            made = dict(how=how or "yes", note=self.worded(note), file=seen.get("file", ""), tries=seen.get("tries"))
            if m[1].isdigit() and (now := self.last("help", so=lambda e: e["who"] == (who or e["who"]) and e["took"] is not None)):
                self.touch(now)["ways"] = [*[way for way in now["ways"] if way["which"] != m[1]], dict(which=m[1], does=self.does(code), code=code, sure="", **made)]
            elif way := next((way for t in reversed(self.all[-60:]) if t["kind"] == "thought" for way in t["ways"] if way["which"] == m[1] and not way["how"]), None):
                way |= made
                self.touch(next(t for t in self.all if way in t.get("ways", [])))
        elif what == "sure" and (now := self.last("thought", so=lambda e: any(way["how"] for way in e["ways"]))):
            for way in now["ways"]:
                if m := re.search(rf"program {way['which']}: in (\d) of (\d)", e["came"]):
                    way["sure"] = f"{m[1]} of {m[2]}"
            self.touch(now)
        elif what == "move":
            code = lines_of(e["move"])
            self.move = dict(does=self.does(code), code=code, why_raw=e["why"], began=at, ended=None, how="", note="")
            self.begins(self.move)
        elif what == "came" and self.move:
            how, note, _ = ended(e["came"])
            self.ends(at, how, note=self.worded(note), file=self.dream(self.move["code"], at, "what the arm", "step").get("file", ""))
        elif what in ("say", "learnt", "list") and (now := self.last("thought")):
            self.touch(now, **{dict(say="says").get(what, what): e.get("words") or e.get("line") or self.does(e["move"]) or "puts its map of the desk right"})
        elif what == "look":
            claim = re.sub(r" that the hand has just let go of|, at the red ring|\bclear plastic ", "", e["claim"])
            self.add("check", at - took, took=took, claim=claim, how=(re.match(r"yes|no|hidden", e["says"].lower()) or ["hidden"])[0], says=re.sub(r"^(yes|no|hidden)\W*", "", e["says"], flags=re.I))
        elif what == "heard":
            self.add("heard", at, words=e["words"])
        elif what == "halt":
            self.add("news", at, words="Somebody has stopped the arm", bad=True)
        elif what == "notes":
            self.add("news", at, words="Has gone through its notebook", more=e["write"].strip())
        elif what in ("mend", "grow") and (words := practised(e["line"])):
            self.add("news", at, words=f"In the background it {words}")
        if what in ("end", "halt", "helped"):  # a thought that was broken off, because something had overtaken it, leaves nothing to read
            for entry in [entry for entry in self.all if entry.get("took", 0) is None and (what != "helped" or entry["who"] == who)]:
                self.touch(entry, kind="gone")


class Story:
    """Makes sense of what the server and brain.py say: which state the arm is in, and each order with all that came of it."""

    def __init__(self):
        self.talk, self.ids, self.n, self.message = [], count(1), 0, ""
        self.sender, self.layout, self.at, self.was, self.status = None, None, 0, None, ("off", "offline", "", "")
        self.goals, self.moved, self.away = None, 0, None  # where the arm is to go, when that last changed, and the entry that says that it has gone
        self.picture, self.pictures = b"", 0  # what the robot's own camera saw last
        self.wrist, self.wrists = b"", 0  # and the one on its wrist
        self.side, self.sides = b"", 0  # and the one at the side
        self.lent = None, 0  # the number of the webcam that this is, and when the server last said so
        self.line = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.line.bind(("127.0.0.1", TOLD))
        self.line.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)  # or a note of brain.py's gets lost among the pictures. Those are only sent once
        self.line.settimeout(.5)
        self.spots = []  # where the tip landed, in keys
        self.turn, self.asks = None, ""  # the order that is at work, and what the last one needs from somebody
        self.moves = {}  # what each learnt move does
        self.known, self.tries = {}, {}  # the functions that brain.py's programs have defined so far, and {a scene of dreams.py: (how many tries with other numbers went well, of how many)}
        self.stream = Stream(self.does, self.worded, self.spoken, lambda *of: self.dreams.find(*of))
        self.running = None  # the server's program: (its entry, its part, when it began)
        self.brain, self.thoughts, self.called = None, OLD, {}  # what brain.py is at, see note(), and that as the pages get it. What to call each thing that has a number
        self.woken = -WAKES  # when it was last started from here
        self.lock = threading.RLock()  # the server tells this on a thread of its own
        self.dreams = dreams.In(DREAMS, lambda port: bool(self.layout) and port == self.layout["port"], self.dreamt)
        self.begin()

    def begin(self):
        """Another text to type."""
        self.pressed, self.pressed_at, self.down, self.right, self.row, self.miss = None, 0, [], True, None, None

    def add(self, kind, text, *parts):
        """An entry in the conversation: an order, somebody else's program, a note, or what happened to the arm."""
        with self.lock:
            entry = dict(id=next(self.ids), kind=kind, at=time.strftime("%H:%M"), text=text, parts=[*parts], answer="", began=None, ended=None)
            self.talk = [*self.talk[-60:], entry]
            return self.touch(entry)

    def touch(self, entry):
        """The pages have to hear of it."""
        entry["n"] = next(self.ids)
        return entry

    def borrowed(self):
        return self.lent[0] if time.monotonic() - self.lent[1] < LENT else None

    def send(self, what):
        """To the server: "stop", or the green button as it said that itself."""
        if self.sender:
            self.line.sendto(json.dumps(what).encode(), self.sender)

    def stop(self):
        """Says it again until the server says that it has, for a second at most."""
        for _ in range(20):
            self.send("stop")
            time.sleep(.05)
            if self.was and self.was["stopped"]:
                break

    # --- orders ---

    def order(self, text):
        """What somebody wants. That is for brain.py: if it isn't at the arm it is started, and stays for the next one. An empty one gets it ready, which takes some seconds."""
        if HALT.match(text):
            threading.Thread(target=self.stop).start()
        elif self.layout and (self.at_it() or self.waking()):
            if text:
                self.send(dict(order=text))  # brain.py hears it from the server, also later, and its note puts it on the page
        elif self.layout:
            self.woken = time.monotonic()
            with open(HERE / "logs" / "brain.txt", "a", encoding="utf-8") as out:
                subprocess.Popen([sys.executable, str(HERE / "brain.py"), *[text] * bool(text), "--stay", "--learn", "--aloud", "--port", str(self.layout["port"]), "--since", str(time.time())],
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=out)

    def waking(self):
        """Has brain.py been started, and isn't there yet?"""
        return time.monotonic() < self.woken + WAKES and not self.at_it()

    def start(self, entry):
        """A text to type: its turn has come."""
        with self.lock:
            self.turn, self.asks, self.thoughts, entry["began"] = entry, "", OLD, time.time()
            self.touch(entry)

    def came(self, text):
        """What came back from the program that types."""
        with self.lock:
            turn, self.turn = self.turn, None
            p, now = turn["parts"][0], time.time()
            last = ([""] + [line for line in map(short, text.splitlines()) if line and not line.startswith(("This is a simulation", "The desk now"))])[-1]
            p |= dict(came=[last and f"“{last}”", text, [], bool(WRONG.search(text.splitlines()[-1]))], over=now)
            turn |= dict(answer=outcome(text, p["facts"], self.was and self.was.get("holds")), ended=now)
            self.touch(turn)

    def write(self, text, moved):
        """Has the arm type a text from the page. One at a time, and only what it can type."""
        signs = self.layout["signs"]
        if self.turn or self.status[0] not in ("ready", "stopped", "bumped") or not 0 < len(text) <= 1000 or {*text} - {*signs, *signs.values(), " ", "\n"}:
            return
        program = f"write({text!r}{', moved=True' * bool(moved)})"  # repr() makes a string of it, whatever is in it: never code
        self.start(self.add("order", f"Type: {text}", part(None, program, "type a text")))
        threading.Thread(target=lambda: asyncio.run(self.run(program)), daemon=True).start()

    async def run(self, program):
        import httpx2
        from mcp.client import Client
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
        patient = create_mcp_http_client(timeout=httpx2.Timeout(30, read=None))  # a call that times out would stop the arm
        try:
            async with Client(streamable_http_client(f"http://127.0.0.1:{self.layout['port']}/mcp", http_client=patient)) as server:
                text = (await server.call_tool("run", dict(program=program))).content[0].text
        except Exception:
            text = "the server didn't answer"
        self.came(text)

    # --- what brain.py says ---

    def at_it(self):
        """Is brain.py at the arm?"""
        return bool(self.brain) and not self.brain["over"]

    def note(self, e, then=(), instead=()):
        """A line of brain.py's log, as soon as that is written: what it has heard, what it thinks, or how a move went. then, instead: what comes after that by its plan, and what if the
        present move fails, as (move, why)."""
        what, at = e["what"], e["at"]
        self.stream.note(e)
        if what == "begin" or not self.brain:
            self.brain = dict(works=False, done=False, began=0, ended=0, sees="", ok=True, why="", heard=[], thoughts=[], moves=[], eyes=[], reflex=[], dreams=[], checks=[])
        b = self.brain
        b |= dict(over=what == "end", latest=at, next=[[self.does(move), move] for move, _ in then], instead=[self.does(move) for move, _ in instead], why=self.worded(then[0][1]) if then else b["why"],
                  dreams=[d for d in b["dreams"] if at - (d["ended"] or at) < 60])
        thought, move = (b["thoughts"] or [{}])[-1], (b["moves"] or [{}])[-1]
        if what in ("asked", "think", "lost", "end") and not thought.get("ended"):
            thought["ended"] = at
        if what == "heard":
            b |= dict(works=True, began=at if b["done"] or not b["began"] else b["began"], done=False, why="", heard=[*b["heard"][-9:], [at, e["words"]]])
            entry = self.add("order", e["words"])
            entry |= dict(began=at, ended=at)
            self.touch(entry)
        elif what == "say":
            for entry in [entry for entry in self.talk if entry["kind"] == "order"][-1:]:
                entry["answer"] = e["words"]
                self.touch(entry)
        elif what == "asked":  # it gets the news and the newest pictures, and thinks about that
            b |= dict(works=True, done=False, began=b["began"] or at, thoughts=[*b["thoughts"][-39:], dict(began=at, ended=None, sees="", why="", ok=True, wrote="")])
        elif what == "think":
            new = dict(sees=self.worded(e["see"]), why=self.worded(e["why"]), ok=not e["ok"])
            thought |= new
            b |= new
        elif what == "learnt":
            thought["wrote"] = e["line"]
        elif what == "lost" and b["works"]:
            b |= dict(sees="It has lost the thread, and goes over all that has happened", ok=False)
        elif what == "move":
            program = lines_of(e["move"])
            b["moves"] = [*b["moves"][-59:], dict(does=self.does(program), kind=kind_of(program), program=program, why=self.worded(e["why"]), began=at, ended=None, how="", note="", came="")]
        elif what == "stop":  # it ends as soon as the arm is up
            move |= dict(how="broken", note=self.worded(e["why"]))
        elif what == "came":
            how, note, came = ended(e["came"])
            move |= dict(ended=at, came=came, how=how, note=self.unnumbered(note) if how in ("worked", "stopped") else move.get("note") or self.unnumbered(note))
        elif what == "idea":
            if e["which"] == "A":  # a new round: what came of the last one is out of date
                b["dreams"] = [d for d in b["dreams"] if not d["ended"]]
            b["dreams"].append(dict(which=e["which"], does=self.does(lines_of(e["program"])), program=e["program"], began=at, ended=None, how="", note="", came=""))
        elif what == "dream":
            dream = next((d for d in b["dreams"] if not d["ended"] and e["which"] == f"program {d['which']}"), None)
            if not dream:  # there was no idea before it: that is what the arm has just begun, or a later step of the plan. Of those only the newest counts
                dream = dict(which="then" if e["which"].startswith("step") else "now", does="", program="")
                b["dreams"] = [*[d for d in b["dreams"] if d["which"] != dream["which"]], dream]
            note, bad = verdict(e["came"])
            dream |= dict(ended=at, note=self.unnumbered(note), how="no" if bad else "", came=e["came"])
        elif what in ("mend", "grow"):  # learn.py, about the job before
            b["practice"] = practised(e["line"]) or b.get("practice", "")
        elif what == "look":  # the quick eyes, as if that was a move
            how, note = dict(yes=("worked", ""), no=("failed", re.sub("^no: ", "", e["says"])), hidden=("unsure", "no picture shows that")).get(re.match(r"\w*", e["says"])[0].lower(), ("unsure", "they couldn't look"))
            claim = re.sub(r" that the hand has just let go of|, at the red ring|\bclear plastic ", "", e["claim"])
            b["checks"] = [*b["checks"][-39:], dict(does=claim, program=e["claim"], why=f"The quick eyes: {e['says']}", began=at - float(e["took"].split()[0]), ended=at, how=f"{how} eyes", note=note, came="")]
        elif what == "halt":
            b |= dict(works=False, why="")
            self.add("state", "somebody stopped it")
        elif what == "end" or e.get("done"):
            b |= dict(works=False, done=b["done"] or e.get("done", False), ended=b["ended"] if b["done"] else at, dreams=[])
        self.thoughts = json.dumps(dict(brain=b))

    def helped(self, s):
        """When the eyes and the trained reflex were at work in the brain's moves, by the last steps of the server: [began, ended, what]."""
        b, steps, news = self.brain, s["steps"], False
        for row, mark in ("eyes", "look"), ("reflex", "by reflex"):
            was = {since: end for since, end, _ in b[row]}
            now = [[since, after[0] if after else None if s["busy"] else was.get(since) or time.time(), what] for (since, what, _), after in zip(steps, [*steps[1:], None]) if mark in what]
            row_now = [*[one for one in b[row] if one[0] < steps[0][0]], *now][-40:]
            b[row], news = row_now, news or row_now != b[row]
        if news:
            self.thoughts = json.dumps(dict(brain=b))

    def does(self, program):
        """In words, for somebody who looks on. "" if it only sees to its own notes."""
        with contextlib.suppress(SyntaxError):
            self.known |= made_in(ast.parse(program))
        words = brief(program, self.called, self.known)
        return words[:1].upper() + words[1:]

    def unnumbered(self, said):
        """What was said, without the numbers that things have on its list: "clear plastic cup 64" is "the cup"."""
        names = {name.split()[-1]: name for name in self.called.values()}
        kinds = "|".join(map(re.escape, {"cup", "thing", "outline", "number", *names}))

        def named(m):
            name = names.get(kind := m[1].lower(), {"number": "it"}.get(kind, f"the {kind}"))
            return name[:1].upper() + name[1:] if m[0][0].isupper() else name
        return re.sub(rf"\b(?:the )?(?:(?:clear|plastic|computer|small|{'|'.join(RGB)}) )*({kinds}) \d+\b", named, said, flags=re.I)

    def spoken(self, thought):
        """What the brain thought, in its own words. Only a thing that it calls by its number gets its name: "piece 7" and "the 7" are a domino. A bare number stays, that may be anything."""
        def named(m):
            name = self.called.get(int(m[2]))
            return m[0] if not name else f"{m[1][:4]}{name.split()[-1]}" if m[1].lower() == "the " else name
        return re.sub(r"\b(the |(?:the )?(?:item|piece|object|block) )(\d+)\b(?![%°/-]|[.,]\d| (?:mm|cm|deg|s|N|of|more)\b| (?!is\b|was\b|has\b|lies\b|stands\b)\w+s\b)", named, self.worded(thought), flags=re.I)

    def worded(self, said):
        """What the brain said, with each move in it in words, and without its numbers."""
        def move(m):
            small = brief(m[0], self.called, self.known)
            return m[1].replace("_", " ") if small == "try something new" else f"“{small}”" if small else "its notes"
        said = re.sub(r"\b([a-z_]+)\([^()]*\)", move, said)
        said = self.unnumbered(said)
        return said[:1].upper() + said[1:]

    def dreamt(self, dream):
        """What goes on in a copy of the desk, for the page: what is tried there, and once that is over what came of it, and what happened when."""
        over, called, scene = dream.get("over"), as_called([name for name, *_ in dream["things"]]), (dream["which"], dream["helper"], dream["at"])
        words = dict(does=self.does("\n".join([*dream["known"].values(), dream["program"]])) or "Look at the desk", tries=self.tries.get(scene))
        if dream["ended"]:
            note, how = came_to(over, called)
            if dream["quiet"]:
                went = [ok for name, ok, *_ in (over or {}).get("trials") or [] if dream["program"].startswith(f"{name}(")]
                if went and went[-1] == (how == "no"):  # brain.py goes by what the move itself promises
                    note, how = ("it did what it should", "") if went[-1] else ("it didn't do what it should", "no")
                did, many = self.tries.get(scene, (0, 0))
                words["tries"] = self.tries[scene] = did + (not how), many + 1
            words |= dict(how=how, note=note, moments=[[float(s), said] for s, what in (line.split(" s: ", 1) for line in (over or {}).get("story", [])) if (said := short(called(what), MOMENTS))])
        return words

    def remember(self):
        """What was thought before this page was started, by brain.py's log."""
        with contextlib.suppress(OSError):
            for line in LOG.read_text("utf-8").splitlines()[-BEFORE:]:
                with contextlib.suppress(Exception):  # a line from before may look otherwise
                    self.stream.note(json.loads(line))
            self.stream.note(dict(what="begin", at=time.time()))

    # --- what the server says ---

    def listen(self):
        while True:
            try:
                data, sender = self.line.recvfrom(1 << 16)
            except (TimeoutError, ConnectionResetError):  # the latter if send() found no server
                data = None
            if data and data[:2] == b"\xff\xd8":
                if sender == self.sender:
                    self.picture, self.pictures = data, self.pictures + 1
            elif data and data[:1] == b"w":
                if sender == self.sender:
                    self.wrist, self.wrists = data[1:], self.wrists + 1
            elif data and data[:1] == b"s":
                if sender == self.sender:
                    self.side, self.sides = data[1:], self.sides + 1
            elif data:
                self.hear(sender, json.loads(data))
            status = self.where()
            if status[0] != self.status[0] and status[0] in ("off", "lost"):
                self.away = self.add("state", dict(off="the arm's server has gone", lost="the arm has lost its cable or its power")[status[0]])
                if status[0] == "off":
                    self.gone()
            elif self.away and status[0] not in ("off", "lost", "late"):
                self.away["text"] += f". At {time.strftime('%H:%M')} it was back"
                self.away = self.touch(self.away) and None
            self.status = status
            down = self.down if time.monotonic() - self.pressed_at < .3 else []
            self.message = json.dumps(dict(status=status, down=down, right=self.right, state=self.was, spots=self.spots[-80:], awake=not self.waking(), busy=bool(self.turn),
                                           asks=self.question(), now=time.time(), key=status[0] == "typing" and wanted(self.was["typing"])))
            self.n += 1

    def hear(self, sender, s):
        if [*s] == ["camera"]:  # borrow()
            self.lent = s["camera"], time.monotonic()
            return
        if "note" in s:  # brain.py's, but there may be another one at a simulated arm
            if self.layout and s["port"] == self.layout["port"]:
                with self.lock:
                    self.note(s["note"], s["next"], s["instead"])
            return
        if sender != self.sender:
            if time.monotonic() - self.at < LATE and (self.layout["real"] or not s["real"]):
                return  # of two servers it follows the first, or the real arm's
            self.gone()
            self.sender, self.layout, self.was, self.spots, self.running, self.asks = sender, None, None, [], None, ""
            self.brain, self.thoughts, self.called = None, OLD, {}
            self.begin()
            self.woken = -WAKES
        if "keys" in s:
            self.layout, self.lent = s, (s["camera"], time.monotonic())
            self.called |= called(s["desk"])
        elif self.layout:
            self.at, s = time.monotonic(), self.layout | s
            if "typing" in s:
                s["typing"] |= {k: s[k] for k in ("keys", "signs", "at")}
            with self.lock:
                if s["brain"] != bool(self.was and self.was["brain"]) and s["brain"] != self.at_it():  # it was there before this page, or has gone without a word
                    self.note(dict(what="there" if s["brain"] else "end", at=time.time()))
                self.see(s)
                if self.at_it() and s["steps"]:
                    self.helped(s)
            self.was = s
            if (goals := s["heard"].get("Goal_Position")) != self.goals:
                self.goals, self.moved = goals, time.monotonic()

    def gone(self):
        """The server has, and so has what ran there. It may already be another one that speaks."""
        if self.was:
            over = self.was | dict(busy=False)
            with self.lock:
                self.see(over)
            self.was = over

    def broke_off(self):
        """Did the last program end early, and was it for an order from here? Then that can go on."""
        entry, p = self.running[:2] if self.running else ({}, {})
        return entry.get("kind") == "order" and bool(p["steps"]) and p["steps"][-1][3]

    def question(self):
        """Does it wait for an answer in words? To that a button is none."""
        return bool(re.search(r"\btell me\b|\?", self.asks)) and "go on" not in self.asks.lower()

    def where(self):
        """The arm's state now: (which, in a word, what somebody has to do, and an order that says they have)."""
        s, silent = self.was, time.monotonic() - self.at
        if not s or silent > GONE:
            return "off", "offline", "", ""
        if silent > LATE:  # on a busy PC it is only slow, and what stood there still holds
            return "late", *self.status[1:]
        said, last = " ".join(s["said"]), s["said"][-1] if s["said"] else ""
        mine = [e["text"].removeprefix("go on: ") for e in self.talk if e["kind"] == "order" and e["began"] and e["began"] != e["ended"] and e["text"] != "done, go on"]  # not what was only answered
        button = s["names"] and not self.turn and not self.question()
        go = "go on" if self.at_it() else f"go on: {mine[-1]}" if button and mine and (self.asks or self.broke_off()) else ""
        _, what, lines = s["steps"][-1]

        def you(what):
            return "you", "waiting for you", what, ""
        if not s["up"]:
            return "lost", "offline", "Check the arm's USB cable and its power.", ""
        if s["stopped"]:
            elsewhere = self.running and self.running[0]["kind"] == "program"  # Claude, in a terminal
            first = ("Say what next" if s["names"] else "Send a text") + (", or let it go on." if go else ", or tell Claude to go on." if elsewhere else ".")
            return "stopped", "stopped", "" if self.turn else (self.asks or first) + " Before it moves, it asks whether the way is clear." * (bool(go) and not s["alone"]), go
        if s["button"]:  # it may have said what for
            if not s["button"][1].startswith(("Go on", "Done", "Let it come")):
                return you("What it goes for is marked in the picture.")
            coming = f"Next: {self.running[1]['says']}\n" if self.running else ""
            return you(sentence(re.sub("^(watch|write): ", "", last)) or f"{coming}Is the way clear? The arm moves as soon as you press this.")
        if not s["busy"]:
            if s["bumped"]:
                return "bumped", "bumped", "It ran into something. Look what it hit, and clear the way.", go
            if self.at_it():
                return ("thinking", "thinking", "", "") if self.brain["works"] else ("ready", "listening", "", "")
            if self.turn or self.waking():
                return "thinking", "starting" if self.turn else "waking up", "", ""
            return ("you", "waiting for your answer", self.asks, "") if self.question() else ("ready", "ready", self.asks, "done, go on" if button and self.thoughts == OLD else "")
        asked = next((line for line in reversed(s["said"]) if line != "jaws: there is nothing between them"), "")
        if asked.startswith("Please"):
            return you(sentence(asked))
        if last.endswith("et go of it now"):
            return you("Let go of it now.")
        if lines and "pull at" in lines[-1]:
            return you(re.sub(".*pull at (.*) now", r"Pull at \1, and it lets go.", last))
        if lines and "here is a hand in the arm's reach" in lines[-1]:
            return you("Take your hand out of the arm's reach, and it goes on.")
        left = [key for key in ("1", "-", "Z", "/", "space") if f"write: got {'the space bar' if key == 'space' else key}." not in said]
        if "show it where the keys are" in said and left:
            return you(f"Press {', '.join(left)} with its tip.")
        if "click where this should go" in said:
            return you("Turn on Sticky Keys: press Shift five times." if {*s["typing"]["text"]} & {*s["signs"]} and not s["typing"]["sticky"] else "Click where the text goes, then press the right arrow key.")
        if last == "write: typing now":
            return "typing", "typing", "", ""
        if what.startswith("watch"):
            return you(sentence(short(last)) + " It tries again soon.") if last.endswith("tries again soon") else ("moving", "watching", "", "")
        return "moving", "moving" if time.monotonic() - self.moved < 1 else "looking" if what.endswith("look") else "holding still", "", ""

    def see(self, s):
        """What is new in s, against the one before it."""
        if self.at_it() or self.brain and [s["program"]] == [move["program"] for move in self.brain["moves"][-1:]]:  # its own notes say more, also of the last one that it began
            return
        was = self.was or dict(busy=False)
        if s["busy"] and (not self.running or s["run"] != self.running[2]):  # another program: the order's, or somebody else's, like Claude's in a terminal
            mine = [p for p in self.turn["parts"] if not p["over"]] if self.turn else []
            last, its = self.running[:2] if self.running else (dict(kind=""), None)
            again = last["kind"] == "program" and its["code"] == s["program"] and s["run"] - (last["ended"] or s["run"]) < 3  # until now that one waited for Go on
            entry = self.turn if mine else last if again else self.add("program", "", part(None, s["program"], plain(s["program"], self.moves)))
            entry["began"] = entry["began"] or s["run"]
            self.thoughts = OLD
            if not mine:
                self.asks = ""  # that is out of date once somebody else has gone on
            p = next((p for p in mine if p["code"] == s["program"]), entry["parts"][-1])  # Opus may have called several at once
            if self.running and self.running[1] is not p:
                self.running[1]["over"] = self.running[1]["over"] or s["run"]
            self.running = entry, p, s["run"]
        if self.running and (s["busy"] or was["busy"]):
            entry, p, _ = self.running
            steps = [step for step in p["steps"] if step[0] < s["steps"][0][0]]  # those are over
            steps += [[since, short(what), "\n".join(filter(None, map(short, said))), any(map(WRONG.search, said))]
                      for since, what, said in s["steps"] if said or time.time() - since > .3]
            new = dict(facts=[[short(fact), so] for fact, so in s["facts"]], steps=steps[-200:], then=short(s.get("then") or ""))  # it may play for hours
            if entry["kind"] == "program":
                says = p["says"] if p["code"] == s["program"] else plain(s["program"], self.moves)
                new |= dict(code=s["program"], says=says, over=None if s["busy"] else time.time())
                entry["ended"] = new["over"]
            if any(p[k] != v for k, v in new.items()):
                stale = p["came"] and outcome(p["came"][1], p["facts"], was.get("holds"))  # the program's answer can get here before its last facts
                p |= new
                if stale and entry["answer"] == stale:
                    entry["answer"] = outcome(p["came"][1], p["facts"], s["holds"])
                self.touch(entry)
        if (t := s.get("typing")) and (before := was.get("typing")):
            self.typing(before, t)

    def add_row(self, kind, text):
        """What came of a key, under the program that types."""
        row = dict(kind=kind)
        self.running[1]["rows"].append(row)
        self.change(row, text)
        return row

    def change(self, row, text):
        row["text"] = text
        self.touch(self.running[0])

    def typing(self, was, t):
        now, m = time.monotonic(), t["map"] and np.array(t["map"])
        if t["text"] != was["text"] or len(was["there"]) > 1 and not t["there"]:
            return self.begin()
        if m is None:
            return
        if was["map"] is None:
            self.spots = []
            return self.add_row("map", f"worked out all {len(t['keys'])} keys, {np.linalg.norm(m[:, 1]):.1f} mm apart")
        key, keys = wanted(was), went(was, t)
        if keys and key:
            odd, last = {*keys} - {key} or {key}, {*self.down}
            self.pressed, self.pressed_at = key, now
            self.down, self.right = keys, keys == [key]
            if not self.right:
                twice = odd in (last, {key})  # the one before once more, as the finger lifts, or this one two times
                self.miss, self.row = self.add_row("wrong", f"{call(min(odd))} came twice" if twice else f"pressed {call(key)}, hit {' and '.join(map(call, keys))}" + " instead" * (key not in keys)), None
            elif key == "\b" and self.miss:
                self.change(self.miss, self.miss["text"].removesuffix(" · took it back") + " · took it back")
            elif key not in ("\b", "shift"):
                self.row = self.row or self.add_row("typed", "")
                self.change(self.row, self.row["text"] + t["there"][-1])
        if t["slip"] != was["slip"]:  # the finger was all the way down: typist.py takes in a fifth of how far that was from the key's middle
            down = now - self.pressed_at < .1
            if at := self.pressed if down else key:
                if not down:
                    self.miss, self.row = self.add_row("wrong", f"pressed {call(at)}, nothing went down"), None
                off = np.linalg.solve(np.array(was["map"])[:2, 1:], 5 * (np.array(t["slip"]) - was["slip"]))
                self.spots.append([*(off + t["keys"][at][:2]), down and self.right])
        if t["map"] != was["map"]:
            if self.miss:
                self.change(self.miss, f"{self.miss['text']} · moved the map {moved(m[:, 0] - np.array(was['map'])[:, 0], m)}")


def ours(scope):
    """Other web pages must not get at the webcams and the buttons through this one, or show it inside themselves."""
    h = HTTPConnection(scope).headers
    host = h.get("host", "")
    return (host.split(":")[0] in ("localhost", "127.0.0.1") and urlsplit(h.get("origin", "//" + host)).netloc == host
            and h.get("sec-fetch-dest") not in ("iframe", "frame", "embed", "object"))


class Files(StaticFiles):
    """The browser asks each time whether they are still the same. Otherwise it goes on with some of the old ones for hours after an update."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def site(webcams, story):
    async def feed(ws):
        await ws.accept()
        try:
            async with asyncio.TaskGroup() as both:
                both.create_task(show(ws))
                both.create_task(press(ws))
        except* (WebSocketDisconnect, RuntimeError):  # the page was closed
            pass

    async def press(ws):
        """The page's buttons. ours() has let it in."""
        while True:
            what = await ws.receive_json()
            if what == "stop":
                threading.Thread(target=story.stop).start()  # goes on when the page is closed right after it
            elif "order" in what:
                story.order(what["order"].strip()[:1000])
            elif "write" in what:
                story.write(what["write"], what["moved"])
            else:
                story.send(what["go"])

    async def show(ws):
        seen, sent, told, was, thought, read, dreamt = 0, {}, 0, None, None, 0, {}
        while True:
            if (now := [(w.wrong, w.keys, w.lent) for w in webcams.values()]) != was:
                was = now
                await ws.send_json(dict(webcams=[dict(wrong=wrong, keys=keys, lent=lent) for wrong, keys, lent in now]))
            if story.n != seen:
                seen = story.n
                await ws.send_text(story.message)
            if new := [e for e in story.talk if e["n"] > told]:
                told = max(e["n"] for e in new)
                await ws.send_json(dict(talk=new))
            if story.thoughts != thought:
                thought = story.thoughts
                await ws.send_text(thought)
            if new := [e for e in story.stream.all if e["n"] > read]:
                read = max(e["n"] for e in new)
                await ws.send_json(dict(stream=new, first=story.stream.all[0]["id"]))
            for dream, poses in [*story.dreams.all.values()]:
                v, k = dreamt.get(dream["n"], (0, 0))
                if dream["v"] != v:
                    await ws.send_json(dict(dream=dream))
                if len(poses) > k:
                    await ws.send_bytes(struct.pack("<II", 9, dream["n"]) + b"".join(poses[k:]))
                dreamt[dream["n"]] = dream["v"], len(poses)
            for i, (n, frame) in enumerate([*((w.n, w.frame) for w in webcams.values()), (story.pictures, story.picture), (story.wrists, story.wrist), (story.sides, story.side)]):
                if n and sent.get(i) != n:
                    sent[i] = n
                    await ws.send_bytes(bytes([i]) + frame)
            await asyncio.sleep(.02)

    async def picture(request):
        webcam = webcams[request.url.path[1:-4]]
        if webcam.wrong:
            return PlainTextResponse(f"{webcam.name} {webcam.wrong}", 503)
        return Response(webcam.frame, media_type="image/jpeg", headers={"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"})

    async def note(request):
        story.add("note", (await request.body()).decode("utf-8", "replace"))
        return PlainTextResponse("It is on the page.\n")

    mimetypes.add_type("text/javascript", ".js")  # Windows may have another idea
    pages = Starlette(routes=[WebSocketRoute("/feed", feed), *(Route(f"/{which}.jpg", picture) for which in webcams), Route("/note", note, methods=["POST"]),
                              Mount("/dreams", StaticFiles(directory=DREAMS)), Mount("/model", StaticFiles(directory=HERE.parent / "model")), Mount("/", Files(directory=HERE / "page", html=True))])

    async def app(scope, receive, send):
        if scope["type"] == "lifespan" or ours(scope):
            await pages(scope, receive, send)
        elif scope["type"] == "http":
            await PlainTextResponse("Only for this computer's own page.", 403)(scope, receive, send)
        else:
            await send({"type": "websocket.close", "code": 1008})
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for which, (name, *_) in WEBCAMS.items():
        ap.add_argument(f"--{which}", default=name, help=f"part of that webcam's name in Windows, or a picture to show in its place, or nothing for none (default {name})")
    args = ap.parse_args()
    story = Story()
    story.remember()
    webcams = {which: Webcam(getattr(args, which), *how, story.borrowed) for which, (_, *how) in WEBCAMS.items()}

    def check():
        while True:
            time.sleep(1)
            for w in webcams.values():
                w.check()

    def always(listen):
        while True:
            try:
                listen()
            except Exception:  # about one packet. If this thread ended, the page would take Stop away
                traceback.print_exc()
                time.sleep(.5)
    cv2.setNumThreads(1)  # the other cores are for the arm
    for f, *what in (check,), (always, story.listen), (always, story.dreams.listen), (webcams["high"].outline,):
        threading.Thread(target=f, args=what, daemon=True).start()
    print(f"Open http://localhost:{PORT}. Ctrl+C ends this, and lets go of the webcams.")
    try:
        uvicorn.run(site(webcams, story), host="127.0.0.1", port=PORT, log_level="warning", ws_per_message_deflate=False, timeout_graceful_shutdown=1)
    finally:
        for w in webcams.values():
            if w.ffmpeg:
                w.ffmpeg.kill()


if __name__ == "__main__":
    main()
