"""Between the arm and its page (live.py). One thread looks at what server.py knows anyway, 30 times a second, and sends that off, whether or
not there is a page. It asks the servos nothing, the arm's thread never waits for it, and an error in here stays in here.

Another one waits for the page's two buttons. Stop always counts. The green one only counts while server.py offers it.
"""
import json
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np

from record import edge
from typist import KEYS, SHIFTED

PAGE = int(os.environ.get("LIVE_PORT", 8020))
PORT = PAGE + 1  # live.py's for this. UDP, on this computer only
HZ = 30


def overhear(bus):
    """Keeps the newest of what the arm's own code reads from the servos and writes to them: {register: {joint: value}}."""
    heard, read, write = {}, bus.sync_read, bus.sync_write

    def sync_read(reg, motors=None, normalize=True, num_retry=0):
        got = read(reg, motors, normalize=normalize, num_retry=num_retry)
        if normalize:
            heard[reg] = heard.get(reg, {}) | got
        return got

    def sync_write(reg, values, normalize=True, num_retry=0):
        write(reg, values, normalize=normalize, num_retry=num_retry)
        if normalize and isinstance(values, dict):
            heard[reg] = heard.get(reg, {}) | values
    bus.sync_read, bus.sync_write = sync_read, sync_write
    return heard


def at_line(thread):
    """Is that thread at work on something, and at which line of the agent's program?"""
    busy, line, frame = False, None, sys._current_frames().get(thread)
    while frame:
        busy |= frame.f_code.co_name == "safely"
        if frame.f_code.co_filename == "<program>":
            line = line or frame.f_lineno  # the innermost, if it is in a function of that
        frame = frame.f_back
    return busy, line


def layout(robot):
    """What hardly ever changes."""
    t, kin = robot.typist, robot.hands.kin
    return dict(real=not robot.sim, blind=robot.blind, names=bool(robot.names), camera=None if robot.sim else robot.args.camera, port=robot.args.port, url=robot.sim and robot.page.view.url,
                program=robot.program[:20000], offsets=kin.offsets, origin=kin.origin, keys=KEYS, signs=SHIFTED, at=t and t.at,
                desk=[[n, thing["name"], robot.eye.pixel(edge(thing))] for n, thing in [*robot.desk.things.items()]] if robot.eye else [],  # brain.py's list, and where that is in the picture
                notes=robot.notebook().splitlines())


def cut(line, most):
    """Its beginning and its end: that is where it says what came of it."""
    return line if len(line) <= most else line[:most - 60] + " ... " + line[-55:]


def state(robot, heard, thread):
    h, t, page = robot.hands, robot.typist, robot.page
    busy, line = at_line(thread)
    s = dict(real=not robot.sim, brain=time.time() - robot.glanced < 30, up=robot.bus.is_connected, busy=busy, line=line, stopped=h.stopped, bumped=robot.stuck > 0 and robot.halted, alone=robot.args.alone,
             button=(page.offer or [None])[0], said=[cut(line, 500) for line in robot.said[-40:]], heard=heard,
             run=robot.steps[0][0], facts=robot.facts, then=robot.then, holds=bool(h.held),  # and the last steps: the page has the ones before that
             steps=[[since, what, [cut(line, 300) for line in said[-8:]]] for since, what, said in robot.steps[-12:]])
    if t:
        s["typing"] = dict(text=getattr(t, "text", ""), there=getattr(t, "there", ""), shift=getattr(t, "shift", 0), map=t.map, slip=t.slip,
                           sticky=bool(t.keyboard.sticky()))
    if not robot.blind:
        s["points"] = [[*p, *(robot.eye.place(p) if robot.eye else ())] for p in page.aimed[1]]
        s["shapes"] = page.shapes
    return s


def tell(robot, thread):
    """thread: the arm's."""
    heard, line, page = overhear(robot.bus), socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ("127.0.0.1", PORT)
    line.bind(("127.0.0.1", 0))

    def send(what):
        line.sendto(what if isinstance(what, bytes) else json.dumps(what, default=lambda v: np.round(v, 4).tolist()).encode(), page)

    def listen():
        while True:
            try:
                data, sender = line.recvfrom(1 << 16)
                if sender == page:
                    what = json.loads(data)
                    robot.stop() if what == "stop" else robot.spoken() if what == "order" else robot.told(what["order"]) if isinstance(what, dict) else robot.page.press(what)
            except Exception:  # Windows raises here whenever send() found no page. Stop has to work after that too
                time.sleep(.001)

    def look():
        shown, program, due, k = {}, None, 0, 0
        while True:
            time.sleep(1 / HZ)
            k += 1
            try:
                again = time.monotonic() > due  # now and then all of it, for a page that came later
                if again or robot.program is not program:
                    program = robot.program
                    send(layout(robot))
                send(state(robot, heard, thread))
                live = [w and time.monotonic() - w.at < 2 and w.im for w in (*robot.webcams, robot.side)]  # no old ones, as if they were from now
                for name, im in zip((b"", b"w", b"s"), live if any(robot.webcams) else [robot.page.aimed[0]]):  # b"w": the one on the wrist, b"s": at the side
                    if im is not None and im is not False and not robot.blind and (again or shown.get(name) is not im and k % 3 == 0):
                        shown[name] = im
                        small = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
                        send(name + cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes())  # a packet can't be over 65 KB
                due = time.monotonic() + 1 if again else due
            except Exception:  # too much for one packet, say. The arm has nothing to do with that
                pass
    for f in look, listen:
        threading.Thread(target=f, daemon=True).start()


def borrow(n):
    """Webcam n, for the arm. A page that is open already may have it, and lets go when it hears this."""
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(json.dumps(dict(camera=n)).encode(), ("127.0.0.1", PORT))
    time.sleep(3)
