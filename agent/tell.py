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


def state(robot, heard, thread):
    h, t, page = robot.hands, robot.typist, robot.page
    busy, line = at_line(thread)
    s = dict(real=not robot.sim, blind=robot.blind, url=page.view.url, up=robot.bus.is_connected, busy=busy, line=line, program=robot.program,
             stopped=h.stopped, halted=robot.halted, bumped=robot.stuck > 0, button=page.go.label if page.go.visible else "", said=robot.said[-40:],
             heard=heard, offsets=h.kin.offsets, origin=h.kin.origin)
    if t:
        s["typing"] = dict(text=getattr(t, "text", ""), there=getattr(t, "there", ""), shift=getattr(t, "shift", 0), map=t.map, slip=t.slip, at=t.at,
                           keys=KEYS, signs=SHIFTED)
    if not robot.blind:
        s["points"] = [[*p, *(robot.eye.place(p) if robot.eye else ())] for p in page.aimed[1]]
    return s


def tell(robot, thread):
    """thread: the arm's."""
    heard, out = overhear(robot.bus), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    short = lambda v: np.round(v, 4).tolist()

    def go_on():
        picture, due = None, 0
        while True:
            time.sleep(1 / HZ)
            try:
                out.sendto(json.dumps(state(robot, heard, thread), default=short).encode(), ("127.0.0.1", PORT))
                if not robot.blind and (robot.page.aimed[0] is not picture or time.monotonic() > due):  # now and then again, for a page that came later
                    picture, due = robot.page.aimed[0], time.monotonic() + 2
                    small = cv2.imencode(".jpg", cv2.resize(picture, (640, 360), interpolation=cv2.INTER_AREA))[1]
                    out.sendto(small.tobytes(), ("127.0.0.1", PORT))
            except Exception:  # too much for one packet, say. The arm has nothing to do with that
                pass
    threading.Thread(target=go_on, daemon=True).start()
