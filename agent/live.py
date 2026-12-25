"""The arm's page: both webcams, the arm in 3D, what it types, what its program is thinking, and the buttons. server.py starts this by
itself. On its own it can run before and after that too.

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
SHORT = [  # what server.py and typist.py say, as short as the page wants it. Nothing at all where the state says it already
    (r"write: (show it where|.*click where this should go|typing now).*|watch: .*press Done|Somebody stopped the arm.*|There is no camera.*|This is a simulation.*", ""),
    (r"write: got (the space bar|.).*", r"shown \1"),
    (r"write: that's all of them.*", "let go of it now"),
    (r"write: (\d+ of \d+) characters are there", r"\1 typed"),
    (r"write: ", ""),
]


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


def short(line):
    for long, brief in SHORT:
        line = re.sub("^" + long, brief, line, flags=re.S)
    return line


class Story:
    """Makes sense of what the server says: which state the arm is in, and what happened, one event at a time."""

    def __init__(self):
        self.events, self.ids, self.n, self.message, self.runs = [], count(1), 0, "", 0
        self.sender, self.layout, self.at, self.was, self.status = None, None, 0, None, ("off", "offline", "")
        self.picture, self.pictures, self.sending = b"", 0, False  # what the robot's own camera saw last. Is a text from the page under way?
        self.wrist, self.wrists = b"", 0  # and the one on its wrist
        self.lent = None, 0  # the number of the webcam that this is, and when the server last said so
        self.line = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.line.bind(("127.0.0.1", TOLD))
        self.line.settimeout(.5)
        self.spots = []  # where the tip landed, in keys
        self.orders, self.quick = Queue(), None  # quick.py's part of the page: None until somebody clicks into its box
        self.begin()

    def begin(self):
        """Another text to type."""
        self.pressed, self.pressed_at, self.down, self.right, self.row, self.miss = None, 0, [], True, None, None

    def add(self, kind, text):
        event = dict(id=next(self.ids), at=time.strftime("%H:%M:%S"), kind=kind)
        self.events = [*self.events[-400:], event]
        self.change(event, text)
        return event

    def change(self, event, text):
        event["text"], event["n"] = text, next(self.ids)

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

    def write(self, text, moved):
        """Has the arm type a text from the page. One at a time, and only what it can type."""
        signs = self.layout["signs"]
        if self.sending or self.status[0] not in ("ready", "stopped", "bumped") or not 0 < len(text) <= 1000 or {*text} - {*signs, *signs.values(), " ", "\n"}:
            return
        self.sending = True  # repr() makes a string of it, whatever is in it: never code
        threading.Thread(target=lambda: asyncio.run(self.run(f"write({text!r}{', moved=True' * bool(moved)})")), daemon=True).start()

    def order(self, text):
        """What somebody wants, for quick.py. An empty one gets that ready: it takes some seconds."""
        if not self.quick:
            self.quick = dict(ready=False, busy=False, ask="", at=None, layers={})
            threading.Thread(target=lambda: asyncio.run(self.think()), daemon=True).start()
        if text and not self.quick["busy"]:
            self.quick |= dict(busy=True, ask=text, layers={}, at=None)
            self.orders.put(text)

    async def think(self):
        from quick import layers

        def tell(layer, text, seconds):
            self.quick["at"] = layer
            if text:
                self.quick["layers"][layer] = [text if layer else text.splitlines()[-1], round(seconds, 1)]
        try:
            async with layers(self.layout["port"], tell) as (do, _):
                self.quick["ready"] = True
                while True:
                    await do(await asyncio.to_thread(self.orders.get))
                    self.quick |= dict(busy=False, at=None)
        except (Exception, SystemExit) as e:  # the server has gone, or claude has
            self.add("state", f"the quick layers have ended: {e}")
        self.orders, self.quick = Queue(), None

    async def run(self, program):
        import httpx2
        from mcp.client import Client
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
        patient = create_mcp_http_client(timeout=httpx2.Timeout(30, read=None))  # a call that times out would stop the arm
        try:
            async with Client(streamable_http_client(f"http://127.0.0.1:{self.layout['port']}/mcp", http_client=patient)) as server:
                await server.call_tool("run", dict(program=program))
        except Exception:
            self.add("state", "the server didn't answer")
        self.sending = False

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
            if status[0] != self.status[0] and status[0] in ("off", "lost", "stopped"):
                self.add("state", dict(off="the server has gone", lost="arm disconnected", stopped="somebody stopped it")[status[0]])
            self.status = status
            down = self.down if time.monotonic() - self.pressed_at < .3 else []
            self.message = json.dumps(dict(status=status, down=down, right=self.right, state=self.was, spots=self.spots[-80:], sending=self.sending, quick=self.quick, key=status[0] == "typing" and wanted(self.was["typing"])))
            self.n += 1

    def hear(self, sender, s):
        if [*s] == ["camera"]:  # borrow()
            self.lent = s["camera"], time.monotonic()
            return
        if sender != self.sender:
            if time.monotonic() - self.at < LATE and (self.layout["real"] or not s["real"]):
                return  # of two servers it follows the first, or the real arm's
            self.sender, self.layout, self.was, self.spots = sender, None, None, []
            self.begin()
        if "keys" in s:
            self.layout, self.lent = s, (s["camera"], time.monotonic())
        elif self.layout:
            self.at, s = time.monotonic(), self.layout | s
            if "typing" in s:
                s["typing"] |= {k: s[k] for k in ("keys", "signs", "at")}
            self.see(s)
            self.was = s

    def where(self):
        """The arm's state now: (which, in a word, what somebody has to do)."""
        s = self.was
        if not s or time.monotonic() - self.at > LATE:
            return "off", "offline", ""
        said, last = " ".join(s["said"]), s["said"][-1] if s["said"] else ""
        if not s["up"]:
            return "lost", "offline", "check the arm's USB cable and its power"
        if s["stopped"]:
            return "stopped", "stopped", "send a text, or tell Claude to go on"
        if s["button"]:  # it may have said what for
            return "you", "waiting", last.removeprefix("watch: ") if s["button"][1].startswith(("Go on", "Done")) else ""
        if not s["busy"]:
            return ("bumped", "bumped", "look what it hit, then send a text or tell Claude") if s["bumped"] else ("ready", "ready", "")
        if last.endswith("et go of it now"):
            return "moving", "moving", "let go of it now"
        if "show it where the keys are" in said:
            left = [key for key in ("1", "-", "Z", "/", "space") if f"write: got {'the space bar' if key == 'space' else key}." not in said]
            return "you", "waiting", f"press {'  '.join(left)} with its tip"
        if "click where this should go" in said:
            return "you", "waiting", "turn on Sticky Keys: press Shift five times" if {*s["typing"]["text"]} & {*s["signs"]} and not s["typing"]["sticky"] else "click where the text goes, then press the right arrow key"
        return ("typing", "typing", "") if last == "write: typing now" else ("moving", "moving", "")

    def see(self, s):
        """What is new in s, against the one before it."""
        was = self.was or dict(program="", said=[], typing=None, points=[], busy=False)
        if s["busy"] and (not was["busy"] or s["program"] != was["program"]):  # another program: the page starts anew
            self.events, self.runs = [], self.runs + 1
        same = len(os.path.commonprefix([s["said"], was["said"]]))
        for line in s["said"][same:]:
            if line := short(line):
                self.add("said", line)
        if s.get("points") and s["points"] != was.get("points"):
            self.add("aim", "aims " + " → ".join(f"{p[2]:.0f} mm ahead, {abs(p[3]):.0f} {'left' if p[3] > 0 else 'right'}" for p in s["points"] if p[2:]))
        if (t := s.get("typing")) and (before := was.get("typing")):
            self.typing(before, t)

    def typing(self, was, t):
        now, m = time.monotonic(), t["map"] and np.array(t["map"])
        if t["text"] != was["text"] or len(was["there"]) > 1 and not t["there"]:
            return self.begin()
        if m is None:
            return
        if was["map"] is None:
            self.spots = []
            return self.add("map", f"worked out all {len(t['keys'])} keys, {np.linalg.norm(m[:, 1]):.1f} mm apart")
        key, keys = wanted(was), went(was, t)
        if keys and key:
            odd, last = {*keys} - {key} or {key}, {*self.down}
            self.pressed, self.pressed_at = key, now
            self.down, self.right = keys, keys == [key]
            if not self.right:
                twice = odd in (last, {key})  # the one before once more, as the finger lifts, or this one two times
                self.miss, self.row = self.add("wrong", f"{call(min(odd))} came twice" if twice else f"pressed {call(key)}, hit {' and '.join(map(call, keys))}" + " instead" * (key not in keys)), None
            elif key == "\b" and self.miss:
                self.change(self.miss, self.miss["text"].removesuffix(" · took it back") + " · took it back")
            elif key not in ("\b", "shift"):
                self.row = self.row or self.add("typed", "")
                self.change(self.row, self.row["text"] + t["there"][-1])
        if t["slip"] != was["slip"]:  # the finger was all the way down: typist.py takes in a fifth of how far that was from the key's middle
            down = now - self.pressed_at < .1
            if at := self.pressed if down else key:
                if not down:
                    self.miss, self.row = self.add("wrong", f"pressed {call(at)}, nothing went down"), None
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
        seen, sent, told, was, run = 0, {}, 0, None, None
        while True:
            if (now := [(w.wrong, w.keys, w.lent) for w in webcams.values()]) != was:
                was = now
                await ws.send_json(dict(webcams=[dict(wrong=wrong, keys=keys, lent=lent) for wrong, keys, lent in now]))
            if story.n != seen:
                seen = story.n
                await ws.send_text(story.message)
            new = [e for e in story.events if e["n"] > told]
            if new or story.runs != run:
                told, run = max([told, *(e["n"] for e in new)]), story.runs
                await ws.send_json(dict(events=new, run=run))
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
                              Mount("/model", StaticFiles(directory=HERE.parent / "model")), Mount("/", StaticFiles(directory=HERE / "page", html=True))])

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
    cv2.setNumThreads(1)  # the other cores are for the arm
    for f in (check, story.listen, webcams["high"].outline):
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
