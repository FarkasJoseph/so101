"""The arm's page: what somebody tells it to do and what it answers, how it goes about that, the pictures, and the buttons. server.py
starts this by itself. On its own it can run before and after that too.

    uv run agent/live.py                          then open http://localhost:8020
    curl -d "The h was off" localhost:8020/note   puts a line of yours on the page, for whoever drives the arm
    curl -o now.jpg localhost:8020/high.jpg       the newest picture of a webcam, high or low: only one program at a time can open those

What it shows comes from tell.py, inside the server, and Stop and the green button go back there. While brain.py is at the arm, what that sees and
chooses comes from there, and an order goes to it. Otherwise an order goes to quick.py's three layers. A text to type goes to the server's own tool
`run`, like a program of Claude's. The pictures go to nobody but this computer, except that Claude gets the high camera's when it is woken.
"""
import argparse
import ast
import asyncio
import functools
import json
import mimetypes
import os
import re
import socket
import subprocess
import threading
import time
import traceback
from itertools import count
from pathlib import Path
from queue import Queue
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

import overlay  # noqa: E402

HERE = Path(__file__).parent
PORT = int(os.environ.get("LIVE_PORT", 8020))
TOLD = PORT + 1  # where tell.py says what the arm is doing
LATE, GONE = 1.5, 5  # s without a word from the server: then Stop may not work, and then it isn't running any more
LENT = 60  # s after its last word that a webcam it used stays free for it
WEBCAMS = {  # a part of Windows' name for it, what to ask it for, and how to make JPEGs of that
    "high": ("USB Video Device", ["-vcodec", "mjpeg"], ["-c", "copy", "-bsf:v", "mjpeg2jpeg"]),
    "low": ("LifeCam", ["-pixel_format", "yuyv422"], ["-q:v", "4"]),
}
LAYERS = "The code", "Haiku", "Opus"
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
NEWS = {  # what quick.py puts in front of an order: how it begins, and what that is
    "(That ended with": "how the last program ended", "(Opus took": "Opus's last answer", "(The arm also knows": "the learnt moves",
    "(Things that": "the names of the things it has met", "(The person asked": "what Haiku ran before and how that ended", "It has met": "what is known about them",
    "outline(": "where they lie"}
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


def called(desk):
    """What to call each thing on brain.py's list, in short: "the cup" for a clear plastic cup if there is no other kind of cup, and "domino 4" if there are several."""
    names = [name for _, name, _ in desk]
    ends = [name.split()[-1:] for name in {*names}]
    brief = {name: name.split()[-1] if ends.count(name.split()[-1:]) == 1 else name for name in names if name}
    return {n: f"the {brief[name]}" if name and names.count(name) == 1 else f"{brief.get(name, 'thing')} {n}" for n, name, _ in desk}


def reason(came):
    """Why one of brain.py's moves didn't work, in as few words as that takes."""
    last = re.sub(r"^Line [\d?]+: ", "", came.split(" / ")[-1])
    if "out of reach" in last or "it can't get to" in last:
        return "that is out of its reach"
    if re.match("(?!Runtime)[A-Z][a-z]+Error", last):
        return "a slip in the program"
    last = re.sub(r"""^(\w+\(["'])?(\w+: )?""", "", last).replace("what lies at", "it at")
    last = re.sub(r" at \([^)]*\), so near", " so near", last)
    return re.split(r"\. | at \(|: lay\(|, (?:so|or|and)\b|[\"']\)", last)[0]


def verdict(came):
    """How a program went in brain.py's imagination, as (a line, whether that is bad): what went wrong there last, or else what has become of the thing that it moved last."""
    lines = [re.sub(r"^([\d.]+ s|It said): ", "", line) for line in came.split(" / ")]
    if wrong := [line for line in lines if re.search(r"slips out|ran into|ended there|^Line \d+: ", line)]:
        return reason(wrong[-1]), True
    moved = re.findall(r"[\d.]+ s: (?:the jaws have |they have let go of )?(.*?\d)\b", came)
    if not moved:
        return "nothing has moved" if came.startswith("At the end:") else "it couldn't imagine that", False
    end = re.search(rf" / {re.escape(moved[-1])}: ([^,/]*)", came)  # a long one is cut off before that
    return re.sub(r" [12]\d{3}\b", "", f"{moved[-1]} {end[1] if end else 'has moved'}" + ", after it tipped over" * ("tips over" in came)), False  # those numbers are only the copy's own


def gist(got):
    """What Haiku or Opus got with somebody's words, in short."""
    news = [what for begins, what in NEWS.items() if re.search(rf"^{re.escape(begins)}", got, re.M)]
    what = "your words, said while the arm is at something" if "(Meanwhile)" in got else "your order" if news else "your order and nothing else"
    return what + ", with " * bool(news) + ", ".join(news)


def part(layer, program="", says="", got=None):
    """What a layer got (in short and in full) and comes up with, words or a program, and for a program then what the server does and what came back.
    program: one that is there already. says: what that does, in words."""
    now = time.time()
    return dict(layer=layer, got=got, gives=None, thinks=False, text="", code=program, says=says, came=None, began=now, ended=now if program else None,
                facts=[], steps=[], then="", rows=[], over=None)


class Story:
    """Makes sense of what the server and quick.py say: which state the arm is in, and each order with all that came of it."""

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
        self.into, self.loop = None, None  # quick.py's meanwhile(), and where that runs
        self.orders, self.awake = Queue(), None  # for quick.py's layers. None: they sleep until somebody clicks into the box. False: they are waking up
        self.turn, self.asks = None, ""  # the order that is at work, and what the last one needs from somebody
        self.next = None  # what somebody has said since, that takes its place once the arm is up
        self.moves, self.seen = {}, {}  # what each learnt move does, and the pictures that Opus got
        self.running = None  # the server's program: (its entry, its part, when it began)
        self.brain, self.thoughts, self.called = None, OLD, {}  # what brain.py is at, see note(), and that as the pages get it. What to call each thing that has a number
        self.lock = threading.RLock()  # the server and quick.py tell this on threads of their own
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
        """What somebody wants, for quick.py. It waits for the one before it. An empty one gets the layers ready: that takes some seconds."""
        halt = HALT.match(text)
        if self.at_it():  # brain.py hears it from the server, and its note puts it on the page
            if halt:
                threading.Thread(target=self.stop).start()
            elif text:
                self.send(dict(order=text))
            return
        if self.awake is None and self.layout:
            self.awake = False
            threading.Thread(target=lambda: asyncio.run(self.think()), daemon=True).start()
        if text and self.layout:
            entry = self.add("order", text)
            if not halt:
                self.send("order")  # with --alone that ends a stop
            if self.turn and self.into:
                asyncio.run_coroutine_threadsafe(self.meanwhile(entry), self.loop)
            elif halt:  # something else moves the arm, or Haiku isn't awake yet: that can't wait in line
                threading.Thread(target=self.stop).start()
                entry |= dict(began=time.time(), answer="It has stopped.")
                entry["ended"] = entry["began"]
                self.touch(entry)
            else:
                self.orders.put(entry)

    async def meanwhile(self, entry):
        """What somebody says while the arm is at something else. Haiku changes that, leaves it for later or just answers: see quick.py's."""
        from quick import CHANGES, LATER
        said = await self.into(entry["text"], functools.partial(self.tell, entry=entry))
        with self.lock:
            now = time.time()
            if said == LATER:
                entry["parts"].clear()
                self.orders.put(self.touch(entry))
            elif said != CHANGES:
                for p in entry["parts"]:
                    p |= dict(text=said, ended=now)
                entry |= dict(began=now, ended=now, answer=said, by=len(entry["parts"]))  # Haiku has read it, unless it was a stop
                self.touch(entry)

    def drop(self, id):
        """That one hasn't had its turn yet, and shall not."""
        with self.lock:
            for entry in self.talk:
                if entry["id"] == id and not entry["began"]:
                    entry["kind"] = "dropped"
                    self.touch(entry)

    def start(self, entry):
        """Its turn has come, unless somebody has dropped it."""
        with self.lock:
            if entry["kind"] == "order":
                self.turn, self.asks, self.thoughts, entry["began"] = entry, "", OLD, time.time()
                return self.touch(entry)

    def tell(self, layer, text="", program="", got="", thinks=False, pictures=(), entry=None):
        """quick.py says which layer is at work from now on, or what came of that: see its do(). entry: what that is about, if not the order that is at work."""
        with self.lock:
            now, entry = time.time(), entry or self.turn
            parts = entry["parts"]
            self.moves |= dict(re.findall(r"knows (?:this move: )?(\w+)\(.*?\): (.*?)\)?$", got or text, re.M))
            if not layer:
                return self.came(entry, text, pictures) if text else self.touch(entry)
            if not text and not program:
                if parts:
                    parts[-1]["over"] = parts[-1]["over"] or now
                if parts and layer == 2 and got:  # from Haiku
                    parts[-1]["gives"] = [gist(got) + (" and a picture" if pictures else ". No picture"), got, self.kept(pictures)]
                parts.append(part(layer, got=[gist(got), got] if got and not parts else None))
            else:
                if not parts or parts[-1]["ended"] and not (layer == 1 and program and not parts[-1]["came"]):  # that is Haiku's once more, just as it runs
                    parts.append(part(layer))
                parts[-1] |= dict(text=text, thinks=thinks, code=program, says=program and plain(program, self.moves), ended=now)
                if program and entry is not self.turn:
                    if self.next:  # somebody has changed his mind before that began
                        self.next |= dict(ended=now, answer=ELSE)
                        self.touch(self.next)
                    entry["began"], self.next = now, entry
            self.touch(entry)

    def kept(self, pictures):
        """The numbers by which the page can ask for them."""
        ids = [next(self.ids) for _ in pictures]
        self.seen = dict([*self.seen.items(), *zip(ids, pictures)][-200:])
        return ids

    def came(self, entry, text, pictures):
        """What came back from a program, to whoever wrote it. Opus may have called several at once: then they come back in turn."""
        p = next(p for p in entry["parts"] if p["code"] and not p["came"])
        lines = [re.sub(r"^Line \d+: ", "", short(line)) for line in text.splitlines() if not line.startswith(("This is a simulation", "The desk now"))]
        last = ([""] + [line for line in lines if line])[-1]
        brief = ("what the arm has learnt so far" if re.search("^It (knows|has met) ", text, re.M)
                 else "that this is kept for next time" if last.startswith("for next time") else last and f"“{last}”")
        p |= dict(came=[brief, text, self.kept(pictures), bool(WRONG.search(text.splitlines()[-1]))], over=time.time())
        entry["answer"] = outcome(text, p["facts"], self.was and self.was.get("holds"))
        self.touch(entry)
        if self.next:  # the arm goes over to that now
            self.end()
            self.turn, self.next = self.next, None
            self.turn["answer"] = entry["answer"]  # if it was stopped, that is all that comes of it

    def end(self, answer=""):
        """Done with that order. What a layer said last is the answer, unless a program's outcome came after it."""
        with self.lock:
            turn, self.turn = self.turn, None
            if turn["parts"] and not turn["parts"][-1]["ended"]:
                turn["parts"].pop()  # it had nothing to add
            for p in turn["parts"]:
                p["over"] = p["over"] or time.time()
            last = turn["parts"][-1]["text"] if turn["parts"] else ""
            turn["by"] = turn["parts"][-1]["layer"] if last and not answer else 0  # whose words these are
            turn["answer"], turn["ended"] = answer or last or turn["answer"], time.time()
            self.asks = (turn["by"] and re.search(r"\bPlease\b.*", turn["answer"], re.S) or [""])[0]  # an outcome can have somebody's own "please" in it
            self.touch(turn)

    async def think(self):
        from quick import layers
        try:
            async with layers(self.layout["port"], self.tell) as (do, _, self.into):
                self.awake, self.loop = True, asyncio.get_running_loop()
                while order := await asyncio.to_thread(self.orders.get):
                    while self.turn:  # a text is being typed
                        await asyncio.sleep(.1)
                    if self.start(order):
                        await do(order["text"])
                        self.end()
        except (Exception, SystemExit) as e:  # the server has gone, or claude has
            while isinstance(e, ExceptionGroup):
                e = e.exceptions[0]
            why = f"That didn't work, because the arm's server or Claude has gone: {str(e) or type(e).__name__}. Saying it again wakes them up."
            if self.turn:
                self.end(why)
            self.orders.put(self.next)
            self.next = None
            while not self.orders.empty():  # nobody expects these any more by the time that it is awake again
                if (order := self.orders.get()) and self.start(order):
                    self.end(why)
        self.awake = self.into = None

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
                self.tell(0, (await server.call_tool("run", dict(program=program))).content[0].text)
        except Exception:
            self.tell(0, "the server didn't answer")
        self.end()

    # --- what brain.py says ---

    def at_it(self):
        """Is brain.py at the arm?"""
        return bool(self.brain) and not self.brain["over"]

    def note(self, e, then=(), instead=()):
        """A line of brain.py's log, as soon as that is written: what it has heard, what it thinks, or how a move went. then, instead: what comes after that by its plan, and what if the
        present move fails, as (move, why)."""
        what, at = e["what"], e["at"]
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
            b["moves"] = [*b["moves"][-59:], dict(does=self.does(e["move"]), program=e["move"], why=self.worded(e["why"]), began=at, ended=None, how="", note="", came="")]
        elif what == "stop":  # it ends as soon as the arm is up
            move |= dict(how="broken", note=e["why"])
        elif what == "came":
            how, _, came = e["came"].partition(": ")
            how = "worked" if how == "worked" else "stopped" if "Somebody stopped" in came else "failed" if how == "FAILED" else "broken"
            move |= dict(ended=at, came=came, how=how, note=dict(worked="", stopped="somebody stopped it").get(how, move.get("note") or reason(came)))
        elif what == "idea":
            if e["which"] == "A":  # a new round: what came of the last one is out of date
                b["dreams"] = [d for d in b["dreams"] if not d["ended"]]
            b["dreams"].append(dict(which=e["which"], does=plain(e["program"].replace(" / ", "\n"), {}, self.called), program=e["program"], began=at, ended=None, how="", note="", came=""))
        elif what == "dream":
            dream = next((d for d in b["dreams"] if not d["ended"] and e["which"] == f"program {d['which']}"), None)
            if not dream:  # there was no idea before it: that is what the arm has just begun. Of those only the newest counts
                dream = dict(which="its own move:", program="")
                b["dreams"] = [*[d for d in b["dreams"] if d["which"] != dream["which"]], dream]
            note, bad = verdict(e["came"])
            dream |= dict(ended=at, note=note, how="no" if bad else "", came=e["came"])
        elif what == "look":  # the quick eyes, as if that was a move
            how, note = dict(yes=("worked", ""), no=("failed", e["says"]), hidden=("unsure", "no picture shows that")).get(re.match(r"\w*", e["says"])[0].lower(), ("unsure", "they couldn't look"))
            claim = re.sub(" that the hand has just let go of|, at the red ring", "", e["claim"])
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
        """In words. What it has written itself is told best by its reason, which stands below that."""
        if about := re.match(r"\s*(print\(code|change|keep)\((\w+)", program):
            return {"change": "Mend its move {}()", "keep": "Keep the mended {}()"}.get(about[1], "Read how {}() works").format(about[2])
        words = plain(program, {}, self.called)
        return "A move of its own" if ", then " in words or words == program.strip().split("\n")[-1] else words[:1].upper() + words[1:]

    def worded(self, said):
        """What the brain said, with each move in it as the page calls that."""
        return re.sub(r"\b[a-z_]+\([^()]+\)", lambda move: f"“{self.does(move[0])}”", said)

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
            self.message = json.dumps(dict(status=status, down=down, right=self.right, state=self.was, spots=self.spots[-80:], awake=self.awake, busy=bool(self.turn),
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
            if self.awake:
                self.orders.put(None)  # those layers are the old server's: they get ready anew with the next order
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
            if self.turn:
                p = self.turn["parts"][-1:] or [part(1)]
                return "thinking", f"{LAYERS[p[0]['layer']]} is thinking" if not p[0]["ended"] else "passing that on" if p[0]["steps"] else "starting", "", ""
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
            elif "drop" in what:
                story.drop(what["drop"])
            elif "write" in what:
                story.write(what["write"], what["moved"])
            else:
                story.send(what["go"])

    async def show(ws):
        seen, sent, told, was, thought = 0, {}, 0, None, None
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

    async def seen(request):
        if frame := story.seen.get(request.path_params["n"]):
            return Response(frame, media_type="image/jpeg", headers={"Cross-Origin-Resource-Policy": "same-origin"})
        return PlainTextResponse("That one isn't here any more.", 404)

    async def note(request):
        story.add("note", (await request.body()).decode("utf-8", "replace"))
        return PlainTextResponse("It is on the page.\n")

    mimetypes.add_type("text/javascript", ".js")  # Windows may have another idea
    pages = Starlette(routes=[WebSocketRoute("/feed", feed), *(Route(f"/{which}.jpg", picture) for which in webcams), Route("/note", note, methods=["POST"]),
                              Route("/seen/{n:int}.jpg", seen), Mount("/model", StaticFiles(directory=HERE.parent / "model")), Mount("/", Files(directory=HERE / "page", html=True))])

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
    webcams = {which: Webcam(getattr(args, which), *how, story.borrowed) for which, (_, *how) in WEBCAMS.items()}

    def check():
        while True:
            time.sleep(1)
            for w in webcams.values():
                w.check()

    def listen():
        while True:
            try:
                story.listen()
            except Exception:  # about one packet. If this thread ended, the page would take Stop away
                traceback.print_exc()
                time.sleep(.5)
    cv2.setNumThreads(1)  # the other cores are for the arm
    for f in (check, listen, webcams["high"].outline):
        threading.Thread(target=f, daemon=True).start()
    print(f"Open http://localhost:{PORT}. Ctrl+C ends this, and lets go of the webcams.")
    try:
        uvicorn.run(site(webcams, story), host="127.0.0.1", port=PORT, log_level="warning", ws_per_message_deflate=False, timeout_graceful_shutdown=1)
    finally:
        for w in webcams.values():
            if w.ffmpeg:
                w.ffmpeg.kill()


if __name__ == "__main__":
    main()
