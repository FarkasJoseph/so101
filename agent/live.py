"""A page to watch the arm on while server.py runs: both webcams, the arm in 3D, what it types, and what its program is thinking. It can't
move anything.

    uv run agent/live.py                          then open http://localhost:8020. Before or after server.py, that doesn't matter
    curl -d "The h was off" localhost:8020/note   puts a line of yours on the page, for whoever drives the arm
    curl -o now.jpg localhost:8020/high.jpg       the newest picture of a webcam, high or low: only one program at a time can open those

What it shows comes from tell.py, inside the server. The pictures go to nobody but this computer.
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
PORT, TOLD = 8020, 8021  # the page, and tell.py's
LATE = 1.5  # s without a word from the server: then it isn't running
WEBCAMS = {  # a part of Windows' name for it, what to ask it for, and how to make JPEGs of that
    "high": ("USB Video Device", ["-vcodec", "mjpeg"], ["-c", "copy", "-bsf:v", "mjpeg2jpeg"]),
    "low": ("LifeCam", ["-pixel_format", "yuyv422"], ["-q:v", "4"]),
}


class Webcam:
    """Its newest picture, as a JPEG. ffmpeg opens it by its name, since the numbers OpenCV goes by change."""

    def __init__(self, name, ask, make):
        self.name, self.ask, self.make = name, ask, make
        self.frame, self.n, self.at, self.wrong, self.ffmpeg, self.keys = b"", 0, 0, "is being opened", None, None
        threading.Thread(target=self.run, daemon=True).start()

    def source(self):
        if Path(self.name).is_file():  # a picture in its place, to try the page without a webcam
            return ["-loop", "1", "-re", "-framerate", "15", "-i", self.name, "-q:v", "4"]
        known = subprocess.run(["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "none"], capture_output=True).stderr.decode("utf-8", "replace")
        for name in re.findall(r'"(.+)" \(video\)', known):
            if self.name in name:
                return ["-f", "dshow", *self.ask, "-video_size", "1280x720", "-framerate", "15", "-rtbufsize", "30M", "-i", f"video={name}", *self.make]

    def run(self):
        while True:
            if source := self.source():
                self.at = time.monotonic()
                self.ffmpeg = subprocess.Popen(["ffmpeg", "-loglevel", "quiet", "-threads", "1", *source, "-threads", "1", "-f", "mpjpeg", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
                self.film(self.ffmpeg.stdout)
                self.ffmpeg.kill()
            self.wrong = "gives no picture. Does another program have it open?" if source else "isn't plugged in"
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
        if late > 6 and self.ffmpeg:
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
    ways = (across, "right", "left"), (down, "towards the space bar", "towards the numbers"), (d[2], "higher", "lower")
    return ", ".join(f"{abs(v):.1f} mm {more if v > 0 else less}" for v, more, less in ways if abs(v) > .15) or "less than 0.2 mm"


class Story:
    """Makes sense of what the server says: which state the arm is in, and what happened, one event at a time."""

    def __init__(self):
        self.events, self.ids, self.n, self.message = [], count(1), 0, ""
        self.sender, self.layout, self.at, self.was, self.status = None, None, 0, None, ("off", "Nothing is running", "Start agent/server.py")
        self.picture, self.pictures = b"", 0  # what the robot's own camera saw last
        self.spots, self.first, self.off = [], None, ""  # where the tip landed, in keys. The map as it was at first, and how far it has moved since
        self.begin()

    def begin(self):
        """Another text to type."""
        self.keys, self.wrong, self.began, self.ended = 0, 0, None, None
        self.pressed, self.pressed_at, self.down, self.right, self.row, self.miss = None, 0, [], True, None, None

    def add(self, kind, text):
        event = dict(id=next(self.ids), at=time.strftime("%H:%M:%S"), kind=kind)
        self.events = [*self.events[-400:], event]
        self.change(event, text)
        return event

    def change(self, event, text):
        event["text"], event["n"] = text, next(self.ids)

    def listen(self):
        inbox = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        inbox.bind(("127.0.0.1", TOLD))
        inbox.settimeout(.5)
        while True:
            try:
                data, sender = inbox.recvfrom(1 << 16)
            except TimeoutError:
                data = None
            if data and data[:2] == b"\xff\xd8":
                if sender == self.sender:
                    self.picture, self.pictures = data, self.pictures + 1
            elif data:
                self.hear(sender, json.loads(data))
            status = self.where()
            if status[0] != self.status[0] and status[0] not in ("ready", "moving", "typing"):
                self.add("state", f"{status[1]}. {status[2]}")
            self.status = status
            down = self.down if time.monotonic() - self.pressed_at < .3 else []
            self.message = json.dumps(dict(status=status, down=down, right=self.right, state=self.was, spots=self.spots[-80:], keys=self.keys, wrong=self.wrong, off=self.off, key=status[0] == "typing" and wanted(self.was["typing"]),
                                           seconds=self.began and (self.ended or time.monotonic()) - self.began))
            self.n += 1

    def hear(self, sender, s):
        if sender != self.sender:
            if time.monotonic() - self.at < LATE and (self.layout["real"] or not s["real"]):
                return  # of two servers it follows the first, or the real arm's
            self.sender, self.layout, self.was, self.spots, self.first = sender, None, None, [], None
            self.begin()
            self.add("state", "The real arm is on" if s["real"] else "A simulated arm is on")
        if "keys" in s:
            self.layout = s
        elif self.layout:
            self.at, s = time.monotonic(), self.layout | s
            if "typing" in s:
                s["typing"] |= {k: s[k] for k in ("keys", "signs", "at")}
            self.see(s)
            self.was = s

    def where(self):
        """The arm's state now: (which, in a few words, what to do about it)."""
        s = self.was
        if not s or time.monotonic() - self.at > LATE:
            return ("off", "The server has gone", "Nothing drives the arm now") if s else ("off", "Nothing is running", "Start agent/server.py")
        said = " ".join(s["said"])
        if not s["up"]:
            return "lost", "Arm disconnected", "Check its USB cable and its power"
        if s["stopped"]:
            return "stopped", "Stopped", "It holds where it is. Tell Claude when it may go on"
        if s["button"]:
            return "you", "Waits for you", f"Press “{s['button']}” on {s['url'].removeprefix('http://')}"
        if s["busy"] and "show it where the keys are" in said and "that's all of them" not in said:
            return "you", "Your turn: show it the keys", "Take it by the gripper, and with its tip press 1  -  Z  /  and the space bar"
        if s["busy"] and "click where this should go" in said:
            return "you", "Your turn: click where the text goes", "Then press the right arrow key there" + ". Sticky Keys has to be on" * ("Sticky Keys" in said)
        if s["bumped"] and not s["busy"]:
            return "bumped", "It ran into something", "It holds there. The next program first works it loose"
        if s["busy"]:
            return ("typing", "Typing", f"Going for {call(wanted(s['typing']) or ' ')}") if s["said"] and s["said"][-1] == "write: typing now" else ("moving", "At work", "")
        return "ready", "Ready", "It holds still until Claude sends a program"

    def see(self, s):
        """What is new in s, against the one before it."""
        was = self.was or dict(program="", said=[], typing=None, points=[])
        if s["program"] != was["program"]:
            self.add("program", "Claude sent a program")
        same = len(os.path.commonprefix([s["said"], was["said"]]))
        for line in s["said"][same:]:
            self.add("said", line)
        if s.get("points") and s["points"] != was.get("points"):
            self.add("aim", "Aims at " + ", then ".join(f"pixel ({p[0]:.0f}, {p[1]:.0f})" + (f", {p[2]:.0f} mm ahead and {abs(p[3]):.0f} {'left' if p[3] > 0 else 'right'}" if p[2:] else "") for p in s["points"]))
        if (t := s.get("typing")) and (before := was.get("typing")):
            self.typing(before, t)

    def typing(self, was, t):
        now, m = time.monotonic(), t["map"] and np.array(t["map"])
        if t["text"] != was["text"] or len(was["there"]) > 1 and not t["there"]:
            return self.begin()
        if m is None:
            return
        if self.first is None or was["map"] is None:
            self.first, self.off, self.spots = m, "", []
            if was["map"] is None:
                (across, down), turn = np.linalg.norm(m[:, 1:], axis=0), np.degrees(np.arctan2(m[1, 1], m[0, 1])) + 90
                self.add("map", f"From those five it knows where all {len(t['keys'])} are: {across:.1f} mm from key to key, {down:.1f} from row to row, turned by {turn:.0f} deg")
            return
        key, keys = wanted(was), went(was, t)
        if keys and key:
            self.pressed, self.pressed_at, self.began, self.ended, self.keys = key, now, self.began or now, now, self.keys + 1
            self.down, self.right = keys, keys == [key]
            if not self.right:
                self.miss, self.row, self.wrong = self.add("wrong", f"Wanted {call(key)}, got {' and '.join(map(call, keys))}"), None, self.wrong + 1
            elif key == "\b" and self.miss:
                self.change(self.miss, self.miss["text"] + (", Backspace" if self.miss["text"].endswith("Backspace") else ". Backspace"))
            elif key not in ("\b", "shift"):
                self.row = self.row or self.add("typed", "")
                self.change(self.row, self.row["text"] + t["there"][-1])
        if t["slip"] != was["slip"]:  # the finger was all the way down: typist.py takes in a fifth of how far that was from the key's middle
            down = now - self.pressed_at < .1
            if at := self.pressed if down else key:
                if not down:
                    self.miss, self.row, self.wrong = self.add("wrong", f"Wanted {call(at)}, but nothing went down"), None, self.wrong + 1
                off = np.linalg.solve(np.array(was["map"])[:2, 1:], 5 * (np.array(t["slip"]) - was["slip"]))
                self.spots.append([*(off + t["keys"][at][:2]), down and self.right])
        if t["map"] != was["map"]:
            if self.miss:
                self.change(self.miss, f"{self.miss['text']}. So it moves its map {moved(m[:, 0] - np.array(was['map'])[:, 0], m)}")
            self.off = moved(m[:, 0] - self.first[:, 0], m)


def ours(scope):
    """Other web pages must not get at the webcams through this one."""
    h = HTTPConnection(scope).headers
    host = h.get("host", "")
    return host.split(":")[0] in ("localhost", "127.0.0.1") and urlsplit(h.get("origin", "//" + host)).netloc == host


def site(webcams, story):
    async def feed(ws):
        await ws.accept()
        seen, sent, told, was = 0, {}, 0, None
        try:
            while True:
                if (now := [(w.wrong, w.keys) for w in webcams.values()]) != was:
                    was = now
                    await ws.send_json(dict(webcams=[dict(wrong=wrong, keys=keys) for wrong, keys in now]))
                if story.n != seen:
                    seen = story.n
                    await ws.send_text(story.message)
                if new := [e for e in story.events if e["n"] > told]:
                    told = max(e["n"] for e in new)
                    await ws.send_json(dict(events=new))
                for i, (n, frame) in enumerate([*((w.n, w.frame) for w in webcams.values()), (story.pictures, story.picture)]):
                    if n and sent.get(i) != n:
                        sent[i] = n
                        await ws.send_bytes(bytes([i]) + frame)
                await asyncio.sleep(.02)
        except (WebSocketDisconnect, RuntimeError):  # the page was closed
            pass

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
        ap.add_argument(f"--{which}", default=name, help=f"part of that webcam's name in Windows, or a picture to show in its place (default {name})")
    args = ap.parse_args()
    webcams, story = {which: Webcam(getattr(args, which), *how) for which, (_, *how) in WEBCAMS.items()}, Story()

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
