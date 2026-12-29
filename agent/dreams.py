"""What goes on in the copies of the desk, on its way to the arm's page. A copy (twin.py) sends where the arm and all the things are, while it works that out. live.py keeps it and passes it on, and
page/dreams.js draws it.

Each of these is one UDP packet on this computer. It waits for nobody, and is lost if there is no page:
- JSON, as a copy begins with a program: whose try that is, the program, and what lies on the desk
- poses, 20 for each second of the arm's time, some in one packet, after a p: the time (s), the six joints (radians), where each thing is (x, y, z in m), and how each is turned (w, x, y, z), in 4-byte floats
- JSON, once it is through: how that went
A copy is at one program at a time, so what comes from the same sender belongs together.
"""
import contextlib
import json
import os
import socket
import time
from itertools import count

import numpy as np

PAGE = "127.0.0.1", int(os.environ.get("LIVE_PORT", 8020)) + 2
KEPT, FILES = 60, 500  # how many of the newest stay in memory, for a page that is opened later, and how many as files. Mostly 50 to 200 KB each
SILENT = 12  # s without a word from a copy that is at one: then it is gone


class Out:
    """The end of that line in a copy."""
    line = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    line.setblocking(False)

    def __init__(self, twin, whose, program, around):
        """whose: as Brain.whose() says it, or nobody wants to see it. With that come again: all is a little otherwise in here, quiet: it is one of many tries of the same with other numbers, and
        known: the source of all functions that there are. around: the names of what stands around the desk."""
        self.whose, self.poses = whose, b""
        if not whose:
            return
        self.bus = bus = twin.bus
        m, d, named = bus.m, bus.d, [bus.named[name] for name in twin.names.values()]
        self.things, self.soft, self.began, eye = [bus.at[t.name] for t in named], bus.plays[0], bus.t, m.camera("eye").id  # soft: behind each motor the arm gives way a little
        self.send(whose | dict(program=program[:20000], known={name: code for name, code in whose["known"].items() if f"{name}(" in program}, floor=m.geom("desk").pos[2], things=[[t.name, t.shape, t.size, t.parts] for t in named], eye=[*d.cam_xpos[eye], *d.cam_xmat[eye], m.cam_fovy[eye]],
                               around=[[int(g.type[0]), *g.size, *g.pos, *g.quat] for g in map(m.geom, around)]))
        self.pose(), self.end()  # so that there is something to see at once

    def send(self, what):
        with contextlib.suppress(OSError):  # there is no page, or it can't keep up
            self.line.sendto(what if isinstance(what, bytes) else json.dumps(what, default=lambda v: np.round(v, 5).tolist()).encode(), PAGE)

    def pose(self):
        if self.whose:
            d, joints = self.bus.d, self.bus.d.qpos[self.bus.j]
            joints[:5] += d.qpos[self.soft]
            self.poses += np.concatenate(([self.bus.t - self.began], joints, d.xpos[self.things].ravel(), d.xquat[self.things].ravel())).astype("f4").tobytes()
            if len(self.poses) > 1200:
                self.end()

    def end(self, came=None):
        """The poses that haven't gone yet, and then how it went."""
        if self.whose:
            self.send(b"p" + self.poses)
            self.poses = b""
            if came:
                self.send(dict(over={k: came.get(k) for k in ("story", "ends", "took", "trials")} | dict(said=came["said"][-600:])))


class In:
    """The other end, in live.py: the newest dreams by number, each as (what the page has to know of it, all its poses so far). Once one is over it is kept in a file of its own as well, so that
    the page can go through it again hours later: a line of JSON, and after that the poses. Not the quiet ones, there are too many of them."""

    def __init__(self, folder, ours, words):
        """ours(port): does the page show the arm of that server? words(dream): what goes on there in everyday words, as a dict, for the page."""
        self.folder, self.ours, self.words, self.all, self.at, self.ids = folder, ours, words, {}, {}, count(1)  # at: {a copy that is at one: that one, and when it last said something}
        folder.mkdir(parents=True, exist_ok=True)
        files = sorted(folder.glob("*.dream"))
        for old in files[:-FILES]:
            old.unlink()
        self.before = [json.loads(file.open("rb").readline()) for file in files[-FILES:]]  # without their poses
        for dream in self.before[-12:]:  # what a page shows until there is something new
            if self.before[-1]["ended"] - dream["ended"] < 120:
                dream |= dict(n=next(self.ids), v=next(self.ids))
                self.all[dream["n"]] = dream, [(folder / dream["file"]).read_bytes().split(b"\n", 1)[1]]
        self.line = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.line.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.line.settimeout(1)
        self.line.bind(PAGE)

    def listen(self):
        while True:
            with contextlib.suppress(TimeoutError, ConnectionResetError):
                data, copy = self.line.recvfrom(1 << 16)
                if data[:1] == b"{":
                    self.hear(copy, json.loads(data))
                elif copy in self.at:
                    dream, self.at[copy] = self.at[copy][0], (self.at[copy][0], time.monotonic())
                    self.all[dream["n"]][1].append(data[1:])
            for copy in [copy for copy, (_, heard) in self.at.items() if time.monotonic() - heard > SILENT]:
                self.hear(copy, dict(over=None))

    def hear(self, copy, said):
        if copy in self.at:  # so that one is over, also if the copy says nothing of it and has begun with the next
            dream = self.at.pop(copy)[0]
            self.tell(dream, over=said.get("over"), ended=time.time())
            if dream["file"]:
                (self.folder / dream["file"]).write_bytes(json.dumps(dream).encode() + b"\n" + b"".join(self.all[dream["n"]][1]))
        if "over" not in said and self.ours(said["port"]):
            self.tell(dream := dict(n=next(self.ids), began=time.time(), ended=None, file="" if said["quiet"] else f"{time.time_ns() // 1000}.dream"), **said)
            self.at[copy], self.all[dream["n"]] = (dream, time.monotonic()), (dream, [])  # last, because the pages look there at any moment
            for old in [n for n, (other, _) in self.all.items() if other["quiet"] == said["quiet"]][:-KEPT]:
                other = self.all.pop(old)[0]
                self.before += [other] * bool(other["file"])

    def tell(self, dream, **more):
        dream |= more
        dream |= self.words(dream) | dict(v=next(self.ids))  # v: which version of it that is, for a page that has an older one

    def find(self, program, at, *which):
        """The newest dream of that program from before then, or {}. which: how what brain.py calls it may begin."""
        return next((d for d in reversed([*self.before, *(dream for dream, _ in [*self.all.values()])]) if d["which"].startswith(which) and not d["again"] and d["began"] < at < (d["ended"] or at) + 90 and d["program"].strip() == program.strip()), {})
