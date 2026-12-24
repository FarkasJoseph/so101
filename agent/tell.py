"""Tells the live page (live.py) what the arm is doing. A thread of its own looks at what server.py knows anyway, 30 times a second, and
sends that off, whether or not there is a page. It asks the servos nothing, the arm's thread never waits for it, and an error in here
stays in here.
"""
import json
import socket
import sys
import threading
import time

import cv2
import numpy as np

from typist import KEYS, SHIFTED

PORT = 8021  # UDP, on this computer only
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
            line = frame.f_lineno
        frame = frame.f_back
    return busy, line


def layout(robot):
    """What hardly ever changes."""
    t, kin = robot.typist, robot.hands.kin
    return dict(real=not robot.sim, blind=robot.blind, url=robot.page.view.url, program=robot.program[:20000], offsets=kin.offsets, origin=kin.origin,
                keys=KEYS, signs=SHIFTED, at=t and t.at)


def state(robot, heard, thread):
    h, t, page = robot.hands, robot.typist, robot.page
    busy, line = at_line(thread)
    s = dict(real=not robot.sim, up=robot.bus.is_connected, busy=busy, line=line, stopped=h.stopped, bumped=robot.stuck > 0,
             button=page.go.label if page.go.visible else "", said=[line[:500] for line in robot.said[-40:]], heard=heard)
    if t:
        s["typing"] = dict(text=getattr(t, "text", ""), there=getattr(t, "there", ""), shift=getattr(t, "shift", 0), map=t.map, slip=t.slip)
    if not robot.blind:
        s["points"] = [[*p, *(robot.eye.place(p) if robot.eye else ())] for p in page.aimed[1]]
    return s


def tell(robot, thread):
    """thread: the arm's."""
    heard, out = overhear(robot.bus), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(what):
        data = what if isinstance(what, bytes) else json.dumps(what, default=lambda v: np.round(v, 4).tolist()).encode()
        out.sendto(data, ("127.0.0.1", PORT))

    def look():
        picture, program, due = None, None, 0
        while True:
            time.sleep(1 / HZ)
            try:
                again = time.monotonic() > due  # now and then all of it, for a page that came later
                if again or robot.program is not program:
                    send(layout(robot))
                send(state(robot, heard, thread))
                if not robot.blind and (again or robot.page.aimed[0] is not picture):
                    picture = robot.page.aimed[0]
                    send(cv2.imencode(".jpg", cv2.resize(picture, (640, 360), interpolation=cv2.INTER_AREA))[1].tobytes())
                program, due = robot.program, time.monotonic() + 1 if again else due
            except Exception:  # too much for one packet, say. The arm has nothing to do with that
                pass
    threading.Thread(target=look, daemon=True).start()
