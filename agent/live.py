"""The arm's page: what somebody tells it to do and what it answers, how it goes about that, the pictures, and the buttons. server.py
starts this by itself. On its own it can run before and after that too.

    uv run agent/live.py                          then open http://localhost:8020
    curl -d "The h was off" localhost:8020/note   puts a line of yours on the page, for whoever drives the arm
    curl -o now.jpg localhost:8020/high.jpg       the newest picture of a webcam, high or low: only one program at a time can open those

What it shows comes from tell.py, inside the server, and Stop and the green button go back there. A text to type goes to the server's own
tool `run`, like a program of Claude's, and an order goes to quick.py's three layers. The pictures go to nobody but this computer, except that Claude
gets the high camera's when it is woken.
"""
import argparse
import asyncio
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
LATE = 1.5  # s without a word from the server: then it isn't running
LENT = 60  # s after its last word that a webcam it used stays free for it
WEBCAMS = {  # a part of Windows' name for it, what to ask it for, and how to make JPEGs of that
    "high": ("USB Video Device", ["-vcodec", "mjpeg"], ["-c", "copy", "-bsf:v", "mjpeg2jpeg"]),
    "low": ("LifeCam", ["-pixel_format", "yuyv422"], ["-q:v", "4"]),
}
MOVES = "about|again|feel|give|jaws|job|keep|move|pick|place|policy|practice|push|put|sink|stroke|take|twist|watch|write"  # server.py's lines begin with these
SHORT = [  # what server.py and typist.py say, as short as the page wants it. Nothing at all where the state says it already
    (r"write: (show it where|.*click where this should go|typing now|that's all of them).*|watch: .*press Done|job: all 0 .*", ""),
    (r"write: got (the space bar|.).*", r"shown \1"),
    (r"Somebody stopped the arm.*", "somebody stopped it"),
    (r"(.*)\. The (program ended there|next program first).*", r"\1"),
    (rf"(Line \d+: )?({MOVES}): ", r"\1"),
    (r"in a new picture (.*) lies ", r"right: \1 lies "),
    (r"all \d+ are so", "all so"),
    (r"let go of it .*?(, turned|, but|$)", r"let go of it\1"),
    (r"holding the .* where", "holding it where"),
]
SAYS = [  # and what the last line of a program comes to, for somebody who asked for it in words
    (r"Somebody stopped the arm.*", "Stopped: the arm holds where it is"),
    (r"(take|put|sink|jaws|stroke|twist|pick|place|push|The desk now):(?!.*(nothing|early|stuck)).*", "Done"),  # only if that went well
    (r"(Line \d+: )?(.*)\. The (program ended there|next program first).*", r"\2"),
    (rf"({MOVES}): (in a new picture )?", ""),
]
WRONG = re.compile("Trying again|Another way|Something else first|until something changes|ended there(?!, because somebody wants)|Somebody stopped|next program first|nothing between|nobody took|came down on something early|was stuck|Lost the arm")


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
    line = re.sub(r"np\.float64\((.*?)\)", r"\1", line)
    for long, brief in by:
        line = re.sub("^" + long, brief, line, flags=re.S)
    return line


def sentence(line):
    return line[:1].upper() + line[1:] + "." * (line[-1:].isalnum())


def outcome(said, facts):
    """What a program came to, as an answer: its last line, or where all that it has moved is now."""
    lines = said.splitlines()
    if lines[-1].startswith("job: all "):
        so = ", ".join(fact for fact, _ in facts)
        return "Done, and checked in a new picture" + f": {so}" * ("its own" not in so) + "."
    moved = {m[1]: line for line in lines if (m := re.match("move: in a new picture the (.*?) lies ", line))}.values()
    return " ".join(sentence(short(line, SAYS)) for line in (moved if lines[-1] in moved else lines[-1:]))


def part(layer, program=""):
    """What a layer comes up with, words or a program, and for a program then what the server does. program: one that is there already."""
    now = time.time()
    return dict(layer=layer, text="", code=program, began=now, ended=now if program else None, facts=[], steps=[], rows=[], over=None)


class Story:
    """Makes sense of what the server and quick.py say: which state the arm is in, and each order with all that came of it."""

    def __init__(self):
        self.talk, self.ids, self.n, self.message = [], count(1), 0, ""
        self.sender, self.layout, self.at, self.was, self.status = None, None, 0, None, ("off", "offline", "", "")
        self.picture, self.pictures = b"", 0  # what the robot's own camera saw last
        self.wrist, self.wrists = b"", 0  # and the one on its wrist
        self.lent = None, 0  # the number of the webcam that this is, and when the server last said so
        self.line = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.line.bind(("127.0.0.1", TOLD))
        self.line.settimeout(.5)
        self.spots = []  # where the tip landed, in keys
        self.into, self.loop = None, None  # quick.py's meanwhile(), and where that runs
        self.orders, self.awake = Queue(), None  # for quick.py's layers. None: they sleep until somebody clicks into the box. False: they are waking up
        self.turn, self.asks = None, ""  # the order that is at work, and what the last one needs from somebody
        self.running = None  # the server's program: (its entry, its part, when it began)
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
        if self.awake is None and self.layout:
            self.awake = False
            threading.Thread(target=lambda: asyncio.run(self.think()), daemon=True).start()
        if text and self.layout:
            entry = self.add("order", text)
            if self.turn and self.into:
                asyncio.run_coroutine_threadsafe(self.meanwhile(entry), self.loop)
            else:
                self.orders.put(entry)

    async def meanwhile(self, entry):
        """What somebody wants while the arm is at something else: for that, or for later. quick.py asks Haiku."""
        from quick import LATER
        said = await self.into(entry["text"])
        if said == LATER:
            return self.orders.put(entry)
        with self.lock:
            entry |= dict(began=time.time(), ended=time.time(), answer=said)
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
                self.turn, self.asks, entry["began"] = entry, "", time.time()
                return self.touch(entry)

    def tell(self, layer, text="", program="", seconds=0):
        """quick.py says which layer is at work from now on, or what came of that: see its do()."""
        with self.lock:
            now, parts = time.time(), self.turn["parts"]
            if layer and not text and not program:
                if parts:
                    parts[-1]["over"] = parts[-1]["over"] or now
                parts.append(part(layer))
            elif layer:
                if not parts or parts[-1]["ended"]:
                    parts.append(part(layer))
                parts[-1] |= dict(text=text, code=program, ended=now)
            elif text:
                parts[-1]["over"], self.turn["answer"] = now, outcome(text, parts[-1]["facts"])
            self.touch(self.turn)

    def end(self, answer=""):
        """Done with that order. What a layer said last is the answer, unless a program's outcome came after it."""
        with self.lock:
            turn, self.turn = self.turn, None
            if turn["parts"] and not turn["parts"][-1]["ended"]:
                turn["parts"].pop()  # it had nothing to add
            for p in turn["parts"]:
                p["over"] = p["over"] or time.time()
            last = turn["parts"][-1]["text"] if turn["parts"] else ""
            turn["answer"], turn["ended"] = answer or last or turn["answer"], time.time()
            self.asks = (re.search(r"\bPlease\b.*", turn["answer"], re.S) or [""])[0]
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
            why = f"That didn't work, because the arm's server or Claude has gone: {str(e) or type(e).__name__}"
            if self.turn:
                self.end(why)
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
        self.start(self.add("order", f"Type: {text}", part(None, program)))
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
            elif data:
                self.hear(sender, json.loads(data))
            status = self.where()
            if status[0] != self.status[0] and status[0] in ("off", "lost"):
                what = dict(off="the arm's server has gone", lost="the arm has lost its cable or its power")[status[0]]
                if not self.talk or self.talk[-1]["text"] != what:  # on a busy PC it may come and go
                    self.add("state", what)
                if status[0] == "off":
                    self.gone()
            self.status = status
            down = self.down if time.monotonic() - self.pressed_at < .3 else []
            self.message = json.dumps(dict(status=status, down=down, right=self.right, state=self.was, spots=self.spots[-80:], awake=self.awake, busy=bool(self.turn), now=time.time(),
                                           key=status[0] == "typing" and wanted(self.was["typing"])))
            self.n += 1

    def hear(self, sender, s):
        if [*s] == ["camera"]:  # borrow()
            self.lent = s["camera"], time.monotonic()
            return
        if sender != self.sender:
            if time.monotonic() - self.at < LATE and (self.layout["real"] or not s["real"]):
                return  # of two servers it follows the first, or the real arm's
            self.gone()
            self.sender, self.layout, self.was, self.spots, self.running = sender, None, None, [], None
            self.begin()
            if self.awake:
                self.orders.put(None)  # those layers are the old server's: they get ready anew with the next order
        if "keys" in s:
            self.layout, self.lent = s, (s["camera"], time.monotonic())
        elif self.layout:
            self.at, s = time.monotonic(), self.layout | s
            if "typing" in s:
                s["typing"] |= {k: s[k] for k in ("keys", "signs", "at")}
            with self.lock:
                self.see(s)
            self.was = s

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

    def where(self):
        """The arm's state now: (which, in a word, what somebody has to do, and an order that says they have)."""
        s = self.was
        if not s or time.monotonic() - self.at > LATE:
            return "off", "offline", "", ""
        said, last = " ".join(s["said"]), s["said"][-1] if s["said"] else ""
        question = re.search(r"\btell me\b|\?", self.asks) and "go on" not in self.asks  # to that a button is no answer
        button = s["names"] and not self.turn and not question
        go = "go on" if button and (self.asks or self.broke_off()) else ""
        _, what, lines = s["steps"][-1]

        def you(what):
            return "you", "waiting", what, ""
        if not s["up"]:
            return "lost", "offline", "Check the arm's USB cable and its power.", ""
        if s["stopped"]:
            first = "Say what next" if s["names"] else "Send a text"
            return "stopped", "stopped", "" if self.turn else self.asks or first + (", or let it go on with that." if go else ", or tell Claude to go on."), go
        if s["button"]:  # it may have said what for
            if not s["button"][1].startswith(("Go on", "Done", "Let it come")):
                return you("What it goes for is marked in the picture.")
            mine = [e["text"] for e in self.talk if e["kind"] == "order" and e["began"] and not re.fullmatch(r"(done, )?go on\W*", e["text"], re.I)]
            coming = mine[-1] if self.turn and mine else s["program"].split("\n")[0]
            return you(sentence(re.sub("^(watch|write): ", "", last)) or f"Next: {coming}\nIs the way clear? It moves as soon as you press this.")
        if not s["busy"]:
            if s["bumped"]:
                return "bumped", "bumped", "It ran into something. Look what it hit, and clear the way.", go
            return ("thinking", "thinking", "", "") if self.turn else ("ready", "ready", self.asks, "done, go on" if button else "")
        if last.endswith("et go of it now"):
            return you("Let go of it now.")
        if lines and "pull at" in lines[-1]:
            return you(re.sub(".*pull at (.*) now", r"Pull at \1, and it lets go.", last))
        if lines and lines[-1].startswith("There is a hand"):
            return you("Take your hand out of the arm's reach, and it goes on.")
        left = [key for key in ("1", "-", "Z", "/", "space") if f"write: got {'the space bar' if key == 'space' else key}." not in said]
        if "show it where the keys are" in said and left:
            return you(f"Press {', '.join(left)} with its tip.")
        if "click where this should go" in said:
            return you("Turn on Sticky Keys: press Shift five times." if {*s["typing"]["text"]} & {*s["signs"]} and not s["typing"]["sticky"] else "Click where the text goes, then press the right arrow key.")
        if not what.startswith("watch"):
            return ("typing", "typing", "", "") if last == "write: typing now" else ("moving", "moving", "", "")
        return you(sentence(last)) if last.endswith("until something changes") else ("moving", "watching", "", "")

    def see(self, s):
        """What is new in s, against the one before it."""
        was = self.was or dict(busy=False)
        if s["busy"] and (not self.running or s["run"] != self.running[2]):  # another program: the order's, or somebody else's, like Claude's in a terminal
            mine = [p for p in self.turn["parts"] if not p["over"]] if self.turn else []
            last, its = self.running[:2] if self.running else (dict(kind=""), None)
            again = last["kind"] == "program" and its["code"] == s["program"] and s["run"] - (last["ended"] or s["run"]) < 3  # until now that one waited for Go on
            entry = self.turn if mine else last if again else self.add("program", "", part(None, s["program"]))
            entry["began"] = entry["began"] or s["run"]
            if not mine:
                self.asks = ""  # that is out of date once somebody else has gone on
            p = next((p for p in mine if p["code"] == s["program"]), entry["parts"][-1])  # Opus may have called several at once
            if self.running and self.running[1] is not p:
                self.running[1]["over"] = self.running[1]["over"] or s["run"]
            self.running = entry, p, s["run"]
        if self.running and (s["busy"] or was["busy"]):
            entry, p, _ = self.running
            steps = [step for step in p["steps"] if step[0] < s["steps"][0][0]]  # those are over
            steps += [[since, what, "\n".join(filter(None, map(short, said))), any(map(WRONG.search, said))]
                      for since, what, said in s["steps"] if said or time.time() - since > .3]
            new = dict(facts=s["facts"], steps=steps[-200:])  # it may play for hours
            if entry["kind"] == "program":
                new |= dict(code=s["program"], over=None if s["busy"] else time.time())
                entry["ended"] = new["over"]
            if any(p[k] != v for k, v in new.items()):
                p |= new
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
        seen, sent, told, was = 0, {}, 0, None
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
            for i, (n, frame) in enumerate([*((w.n, w.frame) for w in webcams.values()), (story.pictures, story.picture), (story.wrists, story.wrist)]):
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
                              Mount("/model", StaticFiles(directory=HERE.parent / "model")), Mount("/", Files(directory=HERE / "page", html=True))])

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
