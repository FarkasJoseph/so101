"""Gives an agent such as Claude Code the arm. It looks at the desk through a camera and sends short programs of moves, in
pixels: eyes.py turns those into places, and hands.py into motion.

    uv run agent/server.py                      a simulated arm, at a desk with things on it
    uv run agent/server.py --real --camera USB  the real arm, and a webcam on a stand that looks at the desk in front of it
    uv run agent/server.py --real               the real arm at a keyboard: without a camera it can only type
    claude --mcp-config agent/mcp.json          then, in a second terminal: ask it for something

live.py's page, that this starts too, shows the arm and what the agent is aiming at, and has the buttons. The agent gets here over MCP,
the usual way to hand it tools, so another one that speaks MCP can drive too.
"""
import argparse
import ast
import asyncio
import base64
import contextlib
import copy
import ctypes
import dis
import functools
import inspect
import json
import math
import os
import pickle
import socket
import subprocess
import sys
import threading
import time
import traceback
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from os.path import commonprefix
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # or numpy and scipy set 1.4 GB aside

import cv2
import mujoco
import numpy as np
import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver import Image

HERE = Path(__file__).parent
CAM, LOOKING = HERE / "cam.py", HERE / "logs" / "looking"  # the second one is there while the arm looks
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "labs"), str(HERE.parent / "vla")]
import arm  # noqa: E402
import eyes  # noqa: E402
import grain  # noqa: E402
import learn  # noqa: E402
import plain  # noqa: E402
from brain import definitions  # noqa: E402
from cam import PLACES, shelf  # noqa: E402
import skills.gripper  # noqa: E402
from record import FOOT, OPEN, Desk, block, box, raised, rested, seen, upright  # noqa: E402
from hands import FINGER, OVER, PARK, SPEED, WIDEST, Bumped, Hands, Left, Refused, Stopped, alongside, turned  # noqa: E402
from kinematics import Kinematics  # noqa: E402
from sim_arm import SimClock  # noqa: E402
from table import HEIGHT, WIDTH, Table  # noqa: E402
from tasks import TASKS, desk  # noqa: E402
from tell import PAGE, borrow, overhear, tell  # noqa: E402
from typist import PLAIN, SHIFTED, SHOW, Keyboard, Typist  # noqa: E402

PORT = 8013
HOT = 55  # C: a servo this warm gets a rest. At 60 the gripper lets go
EASED = 6  # mm, see upright()
OWN, FAR = 80, 450  # mm: what lies nearer is the arm's own foot, and what lies further out is no concern of brain.py's: the hand gets from 110 to 420
SEES = 105  # mm around the middle of its picture that the wrist's camera shows well
REPLAY = -.3, .3, .7, 1.2, 2., 3.5  # s: what replay() shows, from when the jaws began to close or to open
GIVE = 215, 160, 170, 45  # x, y and z in mm, and the tilt in deg: where it holds something out to somebody at its left front
DARK = 25  # of 255: how bright a picture has to be, on average
IDLE = 20  # s that the arm stays out over the desk with nothing to do
TALL = 18  # mm: the desk's camera is right about where lower things are, so there a second look from the wrist doesn't help
BEHIND = .07  # s: how old the wrist's newest picture is as it comes in
CLEAR = 15  # mm over where the fingers close: until there it minds the desk
ABOUT = """You have a small robot arm on a desk, and a camera that looks at it. Say where things are in pixels of the camera's picture,
(x, y) from its top left corner: it is 1280 wide and 720 high. The arm reaches from about 11 to 33 cm around its own base,
which turns %d deg to its left and %d to its right.
Look first. Afterwards, check in the new picture that what was asked for is really so."""

RUN = """Runs a short Python program that moves the arm, then folds the arm away. You get back what each move did and a new
picture. Put all the moves you are sure of in one program: that is quicker than one at a time. It can call

pick(a, b, high, on=0)   Take hold of a thing, straight down. a and b are the pixels where the two fingers will touch it: on
                         opposite sides of it, halfway up. They close along the line from a to b and open to 7 cm, so go across
                         its narrow way. high: how tall it is in mm. on: how high the thing it stands on is (0: the desk).
                         Good guesses will do. Returns how wide it is in mm
place(at, on=0, turn=None)  Put it down with its middle at pixel `at`, on something `on` mm high. at: the spot itself, not
                         the top of the thing once it stands there. turn: exactly how far to turn it, deg anticlockwise, seen from
                         above. The wrist can't do half a turn in one go: put it down on the way and take it again. The further to
                         the arm's left, the more it can still turn anticlockwise. Without `turn` a thing comes down as it was,
                         or half a turn round if that suits the wrist. The fingers are too thick to go down into a small box with
                         it: give the height of its rim for `on`, and it drops in
push(a, b)               Shut the jaws and slide them over the desk from pixel a to pixel b
grab(a, b, high, on=0)   Take hold like pick, but stay there: for a handle or a lever. The end of the program lets go of it
drop()                   Let go right where it is, and go straight up
watch(name, toward, note)  For what these can't do, like pulling open, turning over or pouring: a person shows it once. Pick or grab
                         the thing first. Then the arm goes soft, they lead it by hand and press Done, and the move is kept. toward:
                         a pixel on the desk that says which way it goes, like the foot of the cup that is poured into. note: for
                         whoever repeats it: what to take hold of and how, and what toward was
again(name, toward)      A move that it has been shown (the look tool lists them), from where you hold such a thing now, with `toward`
                         for the new place
wait(seconds)            Keep still, with what it holds. Not time.sleep(): the gripper would overheat, and Stop wouldn't work
look()                   A new picture, as cv2 has them: (720, 1280, 3), BGR. For a program that finds things itself
mm(pixel, high=0)        Where that pixel is on the desk, or `high` mm over it: (x, y) in mm from the arm's base, x straight
                         ahead of it, y to its left. The camera faces the arm, so its left is the picture's right
pixel(x, y, high=0, wrist=False)  The other way round

and np, cv2 and print. A move that fails raises an error, and the program ends there unless it catches that: the jaws shut
on nothing, a finger came down on something, a place is out of reach. The arm carries things 8 cm over the desk. If it misses
the same way twice, the camera has probably moved since calibrate(): stop there and say so."""
POLICY = """

There is also a small model on this computer that has learned to move the arm by itself:

policy(ask)              It takes over for a while, looking through both cameras. It can be wrong about being done, so look afterwards. Left and
                         right in its sentences are the arm's: its left is the picture's right. It only knows """
DEMO = """

There is a camera on the wrist too, so a program can record examples for a model to learn from:

demo(ask)                `with demo("put the eraser on the note"):` and then the moves, pick and place for example. It keeps what both cameras
                         see and what the arm does until the arm is folded away again. ask: one short sentence, the same for every
                         example of a job. Look before each one, because it should start folded away. If a move fails it is marked as failed, and
                         no model learns from it. forget() on what demo() returned does that to a bad one. agent/programs/play.py makes hundreds"""

NAMES = """Runs a program like the run tool does, but for one that goes by the names of things. It looks where they are when it runs, so it is still right
when things have moved since your last picture, and can be kept for later. It can call all that a program for run can, what the gripper can do by
itself, and

move(name, where, name2, turn=None, at=None)  Take the first thing and put it down at the nearest free place that is `where` from the second: "on", "next to",
                         "left of", "right of", "in front of", "behind", "far left of" and so on, or "away from". All as the arm sees it: its left is the
                         picture's right, and in front of a thing is further away from the arm. name: a few plain words, like "scissors" or "pink
                         eraser". name2: that, or a pixel (x, y), and then `where` can also be "at". The arm works out how to take it and how to turn
                         it so that it fits, and what stands stays upright. turn: or so that it lies like that, see outline(). It looks whether that is so, and tries again. An error
                         if it still isn't. at: the pixel it is near, when there are several, also beyond the picture: pixel(x, y) of what outlines(name, wrist=True) says
job((name, where, name2, turn), ..., keep=0)  Sees to it that all of those are so at the end. It looks, moves what isn't right yet or is in the way, and
                         looks again, until all are so in one picture. For anything of more than one step, a swap too. name can also be "every pen",
                         for all that there are. In place of one of those, two functions: whether something is so, and what makes it so. keep: for so
                         many minutes more it sees to it that they stay so, whatever people do
find(name)               The pixels in the middle of all things of that name, in a new picture: [(x, y), ...]
lies(name, where, name2, turn=None)  Is it so? In a new picture
room(wide, x=220, y=0)   The pixel in the middle of an empty place for something that wide, the one nearest to (x, y) that is 20 cm or more from the base
changed(seconds)         Wait until somebody has changed something on the desk and it is quiet again. Returns the pixels around which it did, or [] after
                         that long. With the arm folded away, or it takes the arm for a change
take(name, at=None)      Only take hold of it. at: the pixel it is near, for when there are several
put(where, name2, at=None, turn=None)  Put down what it took. turn: as for move()
give(name)               Hold it out to somebody on the arm's left, and let go when they pull at it
practice(name)           For a thing that is new: take it again and again until it knows which grips hold
keep(f)                  Keep a function of this program, for all later ones: the look tool lists them. For what may be asked for again: write it with
                         names as its parameters, its imports in it and one line that says what it does, call it, and keep it once it has worked
back(name=None, minutes=None)  Put back all that the last order has moved, or that thing where it lay before it was last moved, or with minutes everything as it
                         lay so long ago. "everything": as it all lay before the first order. It knows that of whatever it has had between its jaws, also when
                         people have moved it since: memory.py keeps a diary of the desk
moved(name=None)         Says who has moved a thing last, when, and where it lay before. Without a name: what has been moved in the last hour
notes                    A dict that later programs find again as you left it: how far a long job has got, say
about(name, note, size=None, soft=None)  Remember a thing: in a sentence what one has to mind with it, and its three sides in mm if you know them. soft=True: a full squeeze crushes it
called(name, at)         For a thing that find() doesn't know by its name: it is the one at this pixel, from now on"""

HAND = """

For what move() and job() can't do, a program for run_by_name has the gripper itself. Places are mm from the middle of the arm's base, x ahead, y to its
left and z over the desk, for the middle between the ends of its two fingers, as far open as they are then: so open them first.

outline(name, at=None, wrist=False)  How a thing lies: a dict of x, y, long, wide, high, and turn: the direction of its long side, deg from x towards y, and to its
                         thin end if it has one, like the blades of scissors. top_x, top_y: the middle of its top, for tall things. wrist: by the wrist's camera, from 10 cm over the thing: go there first
outlines(name, wrist=False)  The same for all of that name, the nearest first. wrist: what the wrist's camera sees from here, also beyond the desk camera's
                         picture, to 45 cm. whole: all of it is in the picture. alone: no other one touches it. fits: as large as that
                         thing is when it lies flat. soft: only for jaws(0, gently=True). beside: what else lies near it, of any other kind, as dicts of x, y, long, wide and turn
bare(places)             Whether the wrist's camera sees bare desk at each of [(x, y), ...]: True, False, or None if that is out of its picture
tall(x, y)               How tall what stands within 45 mm of there is, by the last look with the arm out of the way. 0: nothing over 3 cm. A level hand has its wrist 8 cm over the desk
                         all the way out from the base, so mind what is taller than 4 cm on that line
reach(x, y, z, tilt=0, roll=-90)  Go there, with what it holds. tilt: 0 points the fingers straight down and 90 straight ahead, away from the base. What
                         pointed ahead on a thing it holds points up then. Level it gets 27 to 36 cm out, with z over 45. Pointing down it gets up to
                         z 110 at 12 cm from its base, 160 at 20 and 130 at 30. roll: the wrist, -135 to
                         40. At -90 the jaws close level with the desk, whatever the tilt. Pointing down, they close along roll + atan2(y, x).
                         Returns the tilt that the hand really has there: from 27 cm out on it can't point straight down, and leans
ring(x, y, wide=91, high=77)  Where a clear cup of that size stands by now, by the lines of its rim and its foot: (x, y), or None if it isn't sure. (x, y): where it stood,
                         up to 6 cm from there
stow()                   Folds the arm up, low over its base, until the next order. Last in a program
sink(z)                  Straight down to z, or as low as it can, or until something stops it. Returns how high it is then. With jaws(0): how high a flat thing is, to 2 mm. 0 for what is thinner than 1 cm: from 1 mm on, a coin slips out under a finger
feel(x, y, z, tilt=0, roll=-90)  Slowly and straight there, until something stops it that doesn't give way. Returns how many mm were left then, or 0
stroke(points, tilt=0, roll=-90, speed=40)  In one go through [(x, y, z), ...], at that many mm/s: for drawing, wiping and stirring
twist(deg)               Turn what it holds on the spot, anticlockwise from above, or go back round what it has just let go of: for lids and knobs.
                         From roll -109 it can do 145 at a time, so a whole turn takes jaws(80), twist(-145), jaws(0), twist(145) again. Returns
                         how far it got: less if that is stuck. Something tall: go in over it from 5 cm higher, then feel() down around it
jaws(mm, gently=False, thin=False)   Open or shut them that far, up to 95. 0 takes hold of what is between them: what is known to be soft with little force, what is known to be hard firmly.
                         Anything else they feel first, and if it gives way they squeeze no further. gently=True: with little force in any case, for what is hollow or soft.
                         thin=True: firmly on a thin edge, like a cup's rim. Returns how wide that is, and 0 is nothing. From 60
                         on, the finger that moves ends higher up than the other: by 1 cm at 65, 2 at 80. So take something that wide that much lower
snap(wrist=False)        One more picture for you, of right now: from the desk's camera, or from the one on the wrist. At most four in a program. The
                         program gets it too, as look() returns it
mm(pixel, high=0, wrist=False)  Which place a pixel shows, `high` over the desk. wrist: a pixel of the last snap(wrist=True)"""

TYPING = """

There is a keyboard in front of the arm, this computer's own. A program can type on it:

write(text)              Types that on it with a fingertip, about a second for each character. \\n is Enter and \\t is Tab. It goes to wherever
                         the cursor is. The arm's page asks the person for what it needs, when it needs it: to show it five keys the first
                         time, to click where the text should go, and to press the right arrow key there. So before you start, tell them to
                         look at the page. The arrow moves the cursor too: what the text should replace has to be gone by then. moved=True
                         has the keys shown again, for when the keyboard has moved. It has only what is on a US keyboard, and can't delete.
                         Sending it is up to the person"""

CALIBRATE = """Teaches the arm what the camera sees. For when that has never been done, or the camera has moved. The desk has to be clear: say so
first, and that the arm waits for somebody to press Go on, on its page.
The arm goes to 16 places with its jaws open, and you get a picture of each. Find the end of the finger that doesn't move in every
one: the middle of its rounded tip. It is the one on the picture's right, and the other one, on the motor's side, isn't it. Then call calibrated()."""
WRIST = """
Two more pictures come from the camera on the wrist: the jaws shut, then 4 cm apart. Only one of the fingers moves for that. calibrated()
also takes three pixels of the last picture as `fingers`: the end of the finger that stayed, the end of the one that moved, and the
middle of the hand they grow out of."""

GO_ON = "Go on, the way is clear"
STOPPED = "Somebody stopped the arm. It holds where it is. Ask them before you go on. The next program then waits until they press Go on, on its page."


def down(where, name):
    """In words, for the live page. name: a thing, or a pixel."""
    return f"put it {where} the {name}" if isinstance(name, str) else "put it down"


def jpeg(im, quality=90):
    return Image(data=cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes(), format="jpeg")


def light(v):
    """Whether something that a program has worked out takes less than 20 kB, so no picture. repr() would leave out most of one."""
    try:
        return len(pickle.dumps(v)) < 20000
    except Exception:
        return False


def compiled(file, known={}):
    """The code in that file, a Path or what os.scandir() gives. It is only read again once it has changed: to open sixty moves takes up to a second."""
    when = file.stat().st_mtime_ns
    if known.get(file.name, (0,))[0] != when:
        known[file.name] = when, compile(Path(file).read_text("utf-8"), file.name, "exec")
    return known[file.name][1]


class Webcam:
    """Takes pictures all the time, so that there is always a fresh one."""

    def __init__(self, n):
        self.im, self.n, self.at, self.fresh = None, 0, 0, threading.Condition()
        self.memory = SharedMemory(create=True, size=PLACES * HEIGHT * WIDTH * 3)
        self.process = subprocess.Popen([sys.executable, str(CAM), str(n), self.memory.name], stdout=subprocess.PIPE, creationflags=subprocess.ABOVE_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=self.film, daemon=True).start()
        try:
            for _ in range(15):  # it starts out dark
                self.picture()
        except OSError as e:
            raise SystemExit(e)

    def film(self):
        pictures = shelf(self.memory)
        while got := os.read(self.process.stdout.fileno(), 64):
            im = pictures[got[-1]].copy()
            with self.fresh:
                self.im, self.n, self.at = im, self.n + 1, time.monotonic()
                self.fresh.notify_all()

    def picture(self):
        with self.fresh:
            n = self.n
            if not self.fresh.wait_for(lambda: self.n > n + 1, 8):  # the next one may have begun before now
                raise OSError(f"The camera gives no {WIDTH} x {HEIGHT} picture. Does another program have it open? If not, check its cable and start the server again")
            return self.im

    def now(self):
        """The newest one, without waiting."""
        if time.monotonic() - self.at > .5:
            raise OSError("A camera has stopped sending pictures: check its cable and start the server again")
        return self.im


class Page:
    """What live.py's page asks and shows: tell.py takes it there. In simulation there is also labs/view.py's, with the things on the desk."""

    def __init__(self, kin, sim):
        self.offer, self.aimed, self.shapes = None, None, []
        if sim:
            from view import View
            self.view = View(kin)

    def button(self, label):
        """Offers the green button. Returns a function: has somebody pressed it?"""
        pressed = threading.Event()  # each has its own, so a late click can't press the next one
        self.offer = [time.time(), label], pressed
        return pressed.is_set

    def press(self, what):
        """Somebody did. That only counts for the very button that is on offer now: the time tells two with the same label apart."""
        offer = self.offer
        if offer and offer[0] == what:
            offer[1].set()

    def mouse(self, bus):
        """In simulation your mouse is the hand: arrows on the gripper to drag it by."""
        self.hand = self.view.server.scene.add_transform_controls("/hand", scale=.1, line_width=4, disable_rotations=True, depth_test=False, position=bus.gripper())
        bus.pull(lambda: self.hand.position)

    def aim(self, picture, points, shapes=()):
        """The picture, and the points in it that the next move is about. shapes: [(label, outline)]."""
        self.aimed, self.shapes = (picture, points), shapes


def until(done, skill):
    """The skill, or only its beginning if it is done() before that ends."""
    for goals in skill:
        if done():
            return
        yield goals


def save(file, what):
    """All of it or nothing, also when the PC freezes right after this."""
    with open(new := file.with_suffix(".new"), "w", encoding="utf-8") as f:
        json.dump(what, f, default=lambda v: np.round(v, 1).tolist())
        f.flush()
        os.fsync(f.fileno())  # or the new file can be there with nothing but zeros in it
    for last in (False,) * 9 + (True,):
        try:
            return new.replace(file)
        except PermissionError:  # another program is reading it just now. Such a note mustn't end a move
            last or time.sleep(.1)


def store(file, source):
    """Keeps the source of a move. The one before stays too, in case the new one is worse."""
    file.parent.mkdir(exist_ok=True)
    if file.exists():
        file.replace(file.with_suffix(".before"))
    file.write_text(source.strip() + "\n", "utf-8")


def tried(file, *went):
    """The last ten times that move ran on the real arm, whether it went through. went: how it went just now, each time. A move that has changed starts anew."""
    counts, source = file.parent.with_name("tried.json"), zlib.crc32(file.read_text("utf-8").encode())
    known = json.loads(counts.read_text("utf-8")) if counts.exists() else {}
    runs = known[file.stem]["runs"] if known.get(file.stem, {}).get("source") == source else []
    if went:
        runs = [*runs, *map(bool, went)][-10:]
        save(counts, known | {file.stem: dict(source=source, runs=runs)})
    return runs


def practised(file):
    """How often that move has worked lately, in words: on the real arm, and when practice.py last tried it in simulation. Nothing of what was before it changed."""
    runs = tried(file)
    real = f"On the real arm it went through {sum(runs)} of the last {len(runs)} times. " + "Use another way. " * (len(runs) > 3 and sum(runs) < len(runs) * .7) if runs else ""
    counts = file.parent.with_name("practised.json")
    known = json.loads(counts.read_text("utf-8")).get(file.stem) if counts.exists() else None
    if known and known["source"] == zlib.crc32(file.read_text("utf-8").encode()):
        return real + f"In practice it worked on {known['worked']} of {known['desks']} simulated desks, {known['date']}"
    return real.strip()


class Upset(Refused):
    """Somebody has got in the way of what the arm was about to do."""


class Robot:
    """The arm, its camera, and what a program may ask of them. Everything here has to happen on the same thread."""

    def __init__(self, args, bus=None):
        """bus: the real arm's. Without one it is a simulated arm, at one of tasks.py's desks."""
        self.args, self.sim, clock = args, bus is None, time
        self.blind = not self.sim and args.camera is None
        if self.sim:
            self.ask, things, self.check = desk(args.task, args.seed)
            clock = skills.gripper.time = SimClock(args.fast)
            bus = Table(things, args.view, clock=clock)
            self.camera, self.wrist = bus.picture, lambda: bus.picture("wrist")
            self.now, self.webcams = lambda: (self.camera(), self.wrist()), []
        else:
            high, wrist = [n is not None and Webcam(n) for n in (args.camera, args.wrist)]
            self.camera = high.picture if high else lambda: cv2.putText(
                np.zeros((HEIGHT, WIDTH, 3), np.uint8), "No camera, so it can only type", (300, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)
            self.wrist, self.now = wrist and wrist.picture, lambda: (high.now(), wrist.now())
            self.webcams = [high, wrist]  # for the page
        self.bus, kin = bus, bus.kin if self.sim else Kinematics.load(args.id)
        self.page = None if args.fast else Page(kin, self.sim)
        self.hands = Hands(bus, kin, clock, self.show if self.page else None)
        self.hands.pace = args.pace
        if args.left is not None:
            kin.lo[0] = max(kin.lo[0], -args.left)
        if args.wrist is not None:
            kin.lo[4], kin.hi[4] = np.clip([kin.lo[4], kin.hi[4]], -135, 50)  # deg. At -145 the camera's cable came out
            kin.hi[0] = min(kin.hi[0], 65)  # and at 77 to its right
        self.file, self.eye, self.said, self.places, self.moves = Path(args.eye), None, [], None, HERE / "moves"
        self.fingers = None  # where they are in the wrist camera's picture, for policy.py
        sits = self.file.with_name("wrist.json")  # how that camera sits in the gripper, for eyes.carried()
        self.sits, self.close = json.loads(sits.read_text()) if self.wrist and sits.exists() else None, None
        saved = json.loads(self.file.read_text()) if self.file.exists() else {}
        if saved:
            self.eye, self.hands.shut, self.fingers = eyes.Eye(saved["camera"], saved["desk"], saved["size"]), saved["shut"], saved.get("fingers")
            self.hands.desk, self.hands.bend = self.eye.desk, saved.get("bend", 0.)
        self.small, self.stuck, self.bumps, self.halted = None, 0, 0, args.ask
        self.stood = -1, 0, None  # after how many moves it took the last picture with the wrist's camera, when, and that
        self.ahead = []  # the poses that the arm still has to go through, see reach()
        self.out, self.stowed = None, False  # since when the arm has been waiting out over the desk, and whether it is folded up for good
        self.views = []  # of the desk, by the wrist's camera, since straighten()
        self.wood, self.off, self.turn = None, [], None  # for turned(): the desk's grain, with the arm out of the way, what the last looks showed of it if that was off, and how it has been turned
        self.compared, self.comparing = -np.inf, threading.Lock()  # when it has last found the grain where it should be
        self.since = saved.get("turned", [0, 0, 0])  # how it has been turned in all since the small model has learnt where the camera at the side stands
        if args.policy:
            if args.policy.is_dir():
                now = self.now
                if (args.policy / "touch.pt").exists():  # vla/touch.py's, which looks through the wrist's camera and the one at the side
                    from touch import Policy
                    now = lambda: (self.now()[1], self.side.now())
                elif (args.policy / "small.pt").exists():  # vla/small.py's
                    from small import Policy
                else:  # vla/train.py's
                    from drive import Policy
                self.small = Policy(args.policy, self.hands, now)
            else:
                from policy import Policy
                self.small = Policy(args.policy, self.hands, self.camera, self.wrist)
        if self.small:
            self.small.turned = self.since
        self.apart = 40  # mm between the fingertips, as far as it knows
        self.claims, self.answers = deque(maxlen=20), {}  # what the moves want to know from brain.py's quick eyes, and what those have said: {number: (is it so, in words)}
        self.orders, self.stopped_at, self.glanced = [], 0, 0  # what somebody has said to it, and when. When they have stopped it last, and when brain.py has last looked
        self.desk, self.heard, self.seer = Desk(), overhear(bus), copy.copy(kin)  # for brain.py: what lies there, and the arm's angles and maths for another thread
        self.desk.sides = -kin.hi[0], -kin.lo[0]
        self.desk.went.extend(saved.get("went", []))
        self.hands.standing, self.hands.passes, self.hands.knows, self.hands.around.astray = self.standing, self.passes, self.knows, self.desk.astray
        self.seer.d, self.side = mujoco.MjData(kin.m), getattr(args, "side", None) is not None and Webcam(args.side)
        beside = self.file.with_name("side.json")  # where that camera stands, if somebody has worked it out
        self.side_eye = eyes.Eye(*json.loads(beside.read_text()).values()) if self.side and beside.exists() else None
        bus.sync_read("Present_Position", num_retry=3)
        self.past = deque(maxlen=50)  # those angles in the last second, and when
        threading.Thread(target=self.remember, daemon=True).start()
        self.reel, self.played = deque(maxlen=600), (0, 0)  # what the cameras have seen in the last minute, as JPEGs, and from when to when the last act() was
        threading.Thread(target=self.film, daemon=True).start()
        self.names, self.looked = None, (-1, 0)  # looked: how many moves the arm had made at the last clear look at the desk, and when that was
        if args.names:
            from names import Names
            from sight import Looks
            from watch import Arm
            self.names, self.looks, self.shape = Names(self.hands, bus if self.sim else None), ThreadPoolExecutor(1), Arm(kin)
        self.log = Path(args.log or HERE / "logs" / time.strftime("%Y-%m-%d_%H%M%S"))
        self.log.mkdir(parents=True, exist_ok=True)
        self.trials = []  # of all kept moves that have run: (its name, whether it has done what it gives, whether that was so before)
        self.typist, self.program, self.defined, self.worked_out = None, "", {}, {}  # defined: what the programs so far have, as source. worked_out: their numbers and lists
        self.steps, self.facts = [[time.time(), "", []]], []  # for the live page: [since when, what it does, what it said about that], and [what it sees to, is it so]. None: nobody has looked
        self.then, self.wanted = "", False  # what it does next, and whether somebody waits for it to end its watching
        if not self.sim and args.wrist is None:  # for the keys the wrist has to turn further than the camera's cable goes
            self.typist = Typist(self.hands, Keyboard(), HERE.parent / "calibration" / "keyboard.json", self.interrupt)
        elif self.sim and "keyboard" in bus.at:
            self.typist = Typist(self.hands, bus, self.log / "keyboard.json", self.interrupt)
        log = self.log / "log.jsonl"
        self.calls, self.last, self.snaps = log.read_text().count("\n") if log.exists() else 0, self.camera(), []  # a new start mustn't write over the old pictures
        self.desk_alone = self.last  # with the arm out of the way
        self.plain, self.plain_side = [None if self.sim else plain.Plain(HERE / "logs" / name) for name in ("plain.png", "plain_side.png")]
        self.updated = -np.inf  # when they have last been brought up to date
        self.spots = {(round(r * np.cos(a)), round(r * np.sin(a))): -1e9 for r in (160, 210, 260, 310) for a in np.radians(range(-60, 91, 15))}  # places all over the desk, and when a look has last shown what is there
        self.settled = {}  # {number: (the picture around it when it was last settle()d, its place, how it stood by the list), within how far that has looked for it, whether it could be told}
        self.ringed = deque(maxlen=6)  # the same for the rims that ring() has found: the picture around it, the place, its size, what that said
        self.things = (self.log if self.sim else HERE) / "things.json"
        if self.names:
            from memory import Memory
            self.memory = Memory(self.things.with_name("desk.jsonl"))
            self.names.met = json.loads(self.things.read_text("utf-8")) if self.things.exists() else {}
            self.names.album = Looks(self.things.with_name("looks.npz"))
            if self.webcams and args.watch:
                from watch import Watch
                heard = overhear(bus)  # only this thread can ask the servos
                bus.sync_read("Present_Position", num_retry=3)
                self.names.watch = Watch(self.hands, lambda: [heard["Present_Position"][j] for j in arm.ARM])
                threading.Thread(target=self.names.watch.run, args=(self.webcams[0],), daemon=True).start()  # it waits for the first look
        if self.names and self.eye:
            self.names.look(self.last, self.eye)  # the first look takes seconds
        if self.page:
            self.page.aim(self.last, [])

    def stop(self):
        """By somebody's hand. Then nothing moves until that somebody presses Go on."""
        self.hands.stopped = self.halted = True
        self.stopped_at = time.time()

    def told(self, words, at=0):
        """Somebody has said that, and began to at that time (s). What they said before they stopped the arm counts no more."""
        if at and at < self.stopped_at:
            return "Somebody has stopped the arm since"
        self.memory.asked(words)
        self.names.words_used |= {name for name in self.names.met if name in words.lower()}
        self.orders.append([time.time(), words])
        self.spoken()

    def spoken(self):
        """Somebody has said what they want. With --alone that is as good as Go on, after a stop."""
        if self.args.alone:
            self.halted = False
            if self.page and self.page.offer and self.page.offer[0][1] == GO_ON:
                self.page.press(self.page.offer[0])

    def interrupt(self, key):
        self.say(f"write: the key {key!r} went down, and not by the finger. So somebody pressed it, or the keyboard has moved: then use moved=True")
        self.stop()

    def show(self, q):
        if self.sim:
            self.page.view.show(q, self.bus)
            self.bus.show(self.page.view.server.scene)
        else:
            self.bus.sync_read("Present_Position", ["gripper"], num_retry=3)  # q hasn't got the jaws, and tell.py passes on what it overhears

    def begin(self, what, then=""):
        """What it does from now on, and then, for the live page. The same once more, or what took no time, isn't worth another line."""
        self.then = then
        since, was, said = self.steps[-1]
        if said or was != what and time.time() - since > .3:
            self.steps.append([time.time(), what, []])
        else:
            self.steps[-1][1] = what

    def say(self, *what):
        self.said.append(" ".join(map(str, what)))
        self.steps[-1][2].append(self.said[-1])
        if self.args.program:
            print(self.said[-1], flush=True)

    def answer(self, tool, asked=""):
        """What a tool sends back: what has been said, and a picture. Also goes in the log, in simulation with where things really are."""
        self.calls += 1
        try:
            self.last = self.webcams[0].now() if tool == "act" and self.webcams and self.webcams[0] else self.camera()  # brain.py doesn't look at this one, so its next move needn't wait for it
        except OSError as gone:  # with the picture before that, or nobody would hear of it
            self.say(gone)
        picture, text, snaps, self.snaps = jpeg(self.last, 70 if self.snaps else 90), "\n".join(self.said)[0 if tool == "look" else -8000:], self.snaps[-4:], []  # over 1 MB it wouldn't get through
        for i, im in enumerate([picture, *snaps]):
            (self.log / f"{self.calls:03d}{f'_{i}' * (i > 0)}.jpg").write_bytes(im.data)
        line = dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), tool=tool, asked=asked, said=text, picture=f"{self.calls:03d}.jpg")
        if self.sim:
            line |= dict(clock=self.bus.clock.t, done=self.check(self.bus), typed=self.bus.text, things={n: list(self.bus.place(n)) for n in self.bus.at})
        line |= dict(desk=self.desk.text(), tries=self.desk.tries)  # to set the same desk up in the simulator later
        self.desk.tries = []
        with open(self.log / "log.jsonl", "a") as f:
            f.write(json.dumps(line, default=float) + "\n")
        if self.page:
            self.page.aim(self.last, [])
        return [text or "The desk now:", *snaps, picture]

    # --- the tools ---

    def look(self):
        self.said = ["This is a simulation: a person can lead the arm in watch(), but can't touch anything else."] * self.sim
        if self.blind:
            self.say("There is no camera, so the arm can only type.")
        elif self.eye is None:
            self.say("The camera isn't calibrated yet: calibrate() first.")
        for f in self.moves.glob("*.json"):
            self.say(f"It has been shown {f.stem}: {json.loads(f.read_text())['note']}")
        for f in self.moves.glob("*.py"):
            skill = ast.parse(f.read_text("utf-8")).body[0]
            self.say(f"It knows {skill.name}({ast.unparse(skill.args)}): {ast.get_docstring(skill)} {practised(f)}".strip())
        for name, known in self.names.met.items() if self.names else ():
            grips = known.get("grips", [])
            self.say(f"It has met the {name}: {known['note']} " + f"It held on to it {sum(g[-1] for g in grips)} of {len(grips)} times." * bool(grips))
        if self.names and self.eye and (im := self.camera()).mean() > DARK:
            if not self.out and not self.stowed:
                self.names.look(im, self.eye)
            for name in self.names.met:
                for thing in self.names.things(name):
                    self.say(f"outline({name!r}) is {thing.outline()} now, around the pixel {self.names.pixel(thing.at)}")
            for names, how in self.names.there():
                if not names:
                    self.say(f"Something that it has no name for: {how}")
        return self.answer("look")

    def changed(self):
        """Where the desk has changed since the picture that Claude saw last. The arm was folded away in that one, as it is now."""
        return eyes.changes(self.last, self.camera(), self.eye.reach()) if self.eye else []

    def run_fresh(self, program, names=False):
        """run(), but not on an old picture: somebody may have moved something since, or be reaching in. A program that goes by names doesn't mind."""
        self.program = program  # the live page shows what waits for Go on
        if self.halted and not self.safely(lambda: True):  # it waits for Go on first: until then somebody may clear the way
            return self.answer("run", program)  # stopped again, or it ran into something
        if where := not names and self.changed():
            self.said = [f"Your program hasn't started: the desk has changed since your last picture, around {', '.join(map(str, where))}. This is how it is now."]
            return self.answer("run", program)
        return self.run(program, names)

    def news(self, seconds, then=""):
        """Waits until something on the desk has changed and it is quiet again. Returns the pixels around which it did, or none after that many seconds."""
        self.begin("watch the desk" + f" for {seconds / 60:.0f} min" * (seconds > 90), then)
        clock = self.hands.clock.perf_counter
        end = clock() + seconds
        while clock() < end:
            self.hands.enough |= self.wanted
            self.wait(.1)
            if self.changed():
                self.calm()
                if where := self.changed():  # and not just a hand that came and went
                    return where
        return []

    def calm(self):
        """Waits until whoever does something on the desk is done: at once if a watcher says so, or else when nothing has changed there for a second."""
        if self.names:
            self.memory.hand = True  # what else has moved by the next look wasn't the arm
        if watch := self.names and self.names.watch:
            watch.quiet = 0  # what somebody has just begun may not have come in yet
            while watch.busy():
                self.wait(.03)
            return
        before = None
        while before is None or eyes.changes(before, now, self.eye.reach()):
            before = self.camera()
            self.wait(1)
            now = self.camera()

    def wait_for_change(self, seconds):
        self.said, self.hands.stopped = ["Nothing has changed."], False
        try:
            if where := self.news(seconds):
                self.said = [f"Something has changed, around {', '.join(map(str, where))}."]
        except Stopped:
            pass
        return self.answer("wait_for_change")

    def run(self, program, names=False):
        self.program = program  # for the live page
        if self.names:
            self.memory.begins(program)
        self.safely(lambda: self.follow(program, names))
        return self.answer("run", program)

    def act(self, program):
        """One short move of many, for brain.py. The arm goes on from where it is, and stays where that ends."""
        self.program = program
        if self.halted and self.args.alone:  # a move that waited here would begin with their next word, whatever that is
            self.said = [STOPPED]
            return self.answer("act", program)
        self.hands.moments, began = [], time.monotonic()
        self.desk.ever |= self.desk.things
        self.safely(lambda: self.follow(program, stay=True))
        self.played = began, time.monotonic()
        if not self.hands.held:  # it may have lost that on the way, or put it back after a bump
            self.desk.held = []
            for t in self.desk.things.values():
                if t.pop("inhand", None):
                    t["whole"] = False
        return self.answer("act", program)

    def belief(self):
        """All that it takes for true, for twin.py. For another thread, like glance()."""
        heard, met = self.heard["Present_Position"], self.names.met if self.names else {}
        made = lambda t: t | dict(parts=t.get("parts") or met.get(t["name"], {}).get("parts"))
        small = {k: v for k, v in self.worked_out.items() if light(v)}
        bare = getattr(self.names, "bare", None)
        return json.dumps(dict(things={n: made(t) for n, t in [*self.desk.things.items()]}, held=[made(t) for t in self.desk.held], joints=[heard[j] for j in arm.ARM], wide=self.hands.wide if self.hands.held else 40,
                               n=self.desk.n, went=[*self.desk.went], moves=str(self.moves), defined=self.defined, known=small, bare=bare is not None and base64.b64encode(zlib.compress(np.packbits(bare).tobytes())).decode()), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))

    def shaped(self, name, parts):
        """Keeps what a thing of that name is made of, for other days too."""
        self.names.met.setdefault(name, dict(note="")).update(parts=parts, size=[sum(p[3] for p in parts), max(p[1] for p in parts), max(p[2] for p in parts)])
        save(self.things, self.names.met)

    def safely(self, job, first=""):
        """Folds the arm out of the camera's way and does the job. If that can't be, or is ended early, says why. After a stop,
        or if there is something to say first, it waits for somebody to press Go on."""
        self.said, self.steps, self.facts, self.hands.stopped, self.hands.enough, self.wanted = [], [[time.time(), "", []]], [], False, False, False
        try:
            if self.halted or first:
                if first:
                    self.say(first)
                self.click(GO_ON)
                self.halted = self.hands.stopped
            if not self.out:
                self.fold(back=True)  # after a stop or a bump: otherwise it is folded
            self.cool()
            done = job()
            self.bumps = 0
            return done
        except Refused as e:
            self.say(f"{e}. The program ended there.")
        except Bumped as e:
            self.stuck, self.bumps, self.out = self.stuck + 1, self.bumps + 1, None
            self.halted = self.halted or not self.sim and (not self.args.alone or self.bumps > 3)  # somebody may be reaching in
            line = [f"Line {f.lineno}: " for f in traceback.extract_tb(e.__traceback__) if f.filename == "<program>"]
            self.say(f"{''.join(line[-1:])}{e}. The next program first works it loose and folds it back" + ", once somebody has looked and pressed Go on, on its page" * self.halted + ".")
        except Stopped:
            self.out = None
            self.say(STOPPED)
        except Left:
            self.say(f"The {'watching' if self.wanted else 'program'} ended there, because something else is wanted now.")
        except ConnectionError as e:
            self.say(f"Lost the arm: {e}")
            self.bus.disconnect(False)  # tick() connects again
        finally:
            if not self.sim:  # only now, for some moves run a thousand times in one program
                for name in {name for name, *_ in self.trials}:
                    tried(self.moves / f"{name}.py", *[went for n, went, _ in self.trials if n == name and went is not None][-10:])
                self.trials.clear()

    def follow(self, program, names=False, stay=False):
        """Runs a program, puts the arm away, and says what happened. names: it goes by what it sees now. stay: a short move of many, so the arm goes on from where that ends."""
        world = dict(__name__="__main__", pick=self.pick, place=self.place, push=self.push, grab=self.grab, drop=self.drop, watch=self.watch,
                     again=self.again, wait=self.wait, look=self.see, mm=self.mm, pixel=self.pixel, np=np, cv2=cv2, math=math, print=self.say)
        if self.small:
            world["policy"] = self.policy
        if self.wrist:
            world |= dict(demo=self.demo, miss=self.miss)
        if self.names:
            world |= dict(move=self.move, job=self.job, take=self.take, put=self.put, find=self.find, lies=self.lies, room=self.room, practice=self.practice, code=self.code, change=self.change, keep=self.keep, about=self.about, called=self.called, back=self.back, moved=self.moved,
                          changed=self.news, give=self.give, outline=self.outline, outlines=self.outlines, closer=self.closer, by_eye=self.by_eye, learnt=self.learnt, leans=self.leans, upright=self.upright, bare=self.bare, reach=self.reach, feel=self.feel, stroke=self.stroke, twist=self.twist, sink=self.sink,
                          jaws=self.jaws, hangs=self.hands.hangs, snap=self.snap, stow=self.stow, tall=self.tall, ring=self.ring, shaped=self.shaped, expects=self.expects, sees=self.sees)
            here = "reach", "hangs", "print", "mm", "pixel", "tall", "code", "change", "keep", "about", "upright", "shaped", "expects"  # these don't mind where the arm is
            world |= {name: self.once_there(f) for name, f in world.items() if inspect.ismethod(f) and name not in here}
            self.ahead = []
            if stay:
                world |= dict(desk=self.desk, survey=self.once_there(self.survey), named=self.once_there(self.named), carried=self.once_there(self.carried), tips=self.tips, by_word=self.by_word, unseen=self.unseen, wake=self.names.wake, hands=self.hands)
                exec(compiled(HERE / "acts.py"), world)
            for f in [f for f in os.scandir(self.moves) if f.name.endswith(".py")]:  # after those that it was given, for it may have written one of them anew
                exec(compiled(f), world)
                world[f.name[:-3]] = self.kept(world[f.name[:-3]])
        if self.typist:
            world["write"] = self.write
        notes = self.things.with_name("notes.json")
        world["notes"] = json.loads(notes.read_text("utf-8")) if notes.exists() else {}
        self.given, self.world = dict(world), world
        try:
            world |= self.worked_out
            for name, code in [*self.defined.items()]:  # by the earlier programs
                try:
                    exec(compile(code, name, "exec"), world)
                except Exception as e:  # or it would stop every program from now on
                    self.say(f"{name} is gone: {e!r}")
                    del self.defined[name]
            self.defined |= definitions(program)
            if names:
                self.fresh()
            exec(compile(program, "<program>", "exec"), world)
            self.arrive()
        except (Exception, SystemExit) as e:
            trace = traceback.extract_tb(e.__traceback__)
            line = [f.lineno for f in trace if f.filename == "<program>"] or [getattr(e, "lineno", "?")]
            inside = [f", line {f.lineno} of {f.name}()" for f in trace if f.filename in self.defined]
            self.say(f"Line {line[-1]}{''.join(inside[-1:])}: {e if isinstance(e, Refused) else repr(e)}. The program ended there.")
            with contextlib.suppress(Refused):  # it may have meant to get out of the way
                self.arrive()
        finally:  # also after a bump
            self.worked_out = {k: v for k, v in world.items() if k not in self.given and isinstance(v, (int, float, str, tuple, list, dict, np.ndarray, np.generic))}
        if world["notes"] or notes.exists():
            save(notes, world["notes"])
        if self.stowed:
            return
        if stay:
            self.out = self.hands.clock.perf_counter()
            return
        if self.valid():
            self.out = self.hands.clock.perf_counter()
            return self.say("It has touched nothing, so the arm stays out there. What it hides lies as before.")
        self.fold()
        if self.hands.holding():
            self.say(f"The arm still holds what is about {self.hands.held.wide:.0f} mm wide.")

    def calibrate(self):
        if self.blind:
            return "There is no camera: somebody has to start the server with --camera and a part of its name."
        self.program = "calibrate()"
        first = f"The arm will go to {len(eyes.SHOWN)} places in front of it, and touch the desk." if self.args.ask or not self.sim else ""
        def show():
            pictures, places = eyes.show(self.hands, self.camera)
            return pictures + (self.small.show() if self.small and self.small.fingers else []), places
        shown = self.safely(show, first)
        if self.eye:
            self.hands.desk = self.eye.desk  # until calibrated() has a new one
        if not shown:
            return "\n".join(self.said)
        self.say("Now Claude looks for the fingertip in the pictures")
        pictures, self.places = shown
        for i, im in enumerate(pictures):
            cv2.imwrite(str(self.log / f"place{i + 1}.jpg"), im)
        # a webcam's noise makes big files, and an MCP client may refuse an answer over 1 MB
        return [part for i, im in enumerate(pictures) for part in (f"{i + 1}:", jpeg(cv2.GaussianBlur(im, (5, 5), 0), 12))]

    def calibrated(self, tips, fingers):
        """Fits the camera to where the agent saw the tip in calibrate()'s pictures, and keeps it."""
        self.said = []
        if self.places is None or len(tips) != len(self.places):
            return f"calibrate() first, then give {len(eyes.SHOWN)} tips."
        if self.small and self.small.fingers and len(fingers or []) != 3:
            return "Give the three points of `fingers` too, from the last picture."
        seen = [i for i, tip in enumerate(tips) if tip]
        eye = eyes.fit([tips[i] for i in seen], self.places[seen], (WIDTH, HEIGHT))
        off = np.linalg.norm(eye.pixel(self.places[seen]) - [tips[i] for i in seen], axis=1)
        bad = [f"{i + 1} by {o:.0f}" for i, o in zip(seen, off) if o > (25 if self.places[i][2] < 30 else 60)]  # the real arm's own idea is off by up to a cm
        if bad or len(seen) < 8:
            return "Not saved. " + (f"These don't fit with the others: picture {', '.join(bad)} pixels. Look at them again." if bad else "That needs at least 8 of them.")
        self.eye, self.hands.desk, self.fingers = eye, eye.desk, fingers or self.fingers
        self.save_eye()
        self.say(f"Saved. The tips are off by {np.median(off):.1f} pixels in the middle and {off.max():.1f} at most.")
        return self.said[-1]

    def save_eye(self):
        file = self.log / "eye.json" if self.sim else self.file  # the simulation's own is in git
        file.parent.mkdir(exist_ok=True)
        save(file, dict(camera=self.eye.camera.tolist(), desk=self.eye.desk.tolist(), size=self.eye.size, shut=self.hands.shut, bend=self.hands.bend, fingers=self.fingers, went=[*self.desk.went], turned=self.since))

    def straighten(self, eye, im, views):
        """Somebody may have bumped the camera over the desk: by the desk's grain it sees that, and puts it right. By the views at a wrist_roll of about -90, where the arm was measured."""
        try:
            new, off, left = grain.refit(eye, im, [v[:2] for v in views if not v[2]]) or (None, 0, 0)
            if turned := grain.compare(eye, grain.flat(im, eye), [v[:2] for v in views if v[2]]):
                print(f"With the wrist turned, its camera sees the desk {grain.error(eye, eye, turned):.1f} mm from where it is. If that is over 5: see wrist_axis in the arm's calibration")
        except Exception as e:  # it is only a check
            return print(f"Can't check the camera: {e!r}")
        if off:
            print(f"The camera over the desk is {off:.1f} mm off, and could be {left:.1f}")
        if off > 3 and left < off / 2 and eye is self.eye:
            self.eye = new
            self.save_eye()

    def turned(self, eye, view):
        """Somebody may have turned the arm on the desk. A look from above tells, by the grain, and two if it seems so. right() then puts right what comes of it. This takes seconds, so it runs alongside, only one
        at a time and once a minute: with one for every look, ten of them held up all that the arm does."""
        if time.monotonic() - self.compared < 60 or not self.comparing.acquire(blocking=False):
            return
        try:
            if self.wood is None or self.wood[0] is not eye:
                self.wood = eye, grain.flat(self.desk_alone, eye)
            found = grain.compare(eye, self.wood[1], [view[:2]])
            if found and eye is self.eye:
                self.off = [*self.off, *found] if grain.turned(found)[1] > 5 and len(self.off) < 4 else []
                if len(self.off) > 1 and (turned := grain.turned(self.off))[2] < 3:
                    self.turn = turned[0]
            if not self.off:
                self.compared = time.monotonic()
        finally:
            self.comparing.release()

    def right(self):
        """Before the next look: the two cameras beside the arm stayed where they were as it was turned, and so did what they have seen."""
        turn, self.turn, self.off = self.turn, None, []
        self.since = [float(self.since[0] + turn[0]), *grain.forth(self.since, [turn[1:]])[0].tolist()]
        if self.small:
            self.small.turned = self.since
        self.eye, self.side_eye = [eye and grain.after(eye, turn) for eye in (self.eye, self.side_eye)]
        for t in self.desk.things.values():
            if t.get("near") is False:
                (t["x"], t["y"]), t["turn"] = grain.back(turn, [(t["x"], t["y"])])[0], t["turn"] - turn[0]
        self.save_eye()
        if self.side_eye and not self.sim:
            save(self.file.with_name("side.json"), dict(camera=self.side_eye.camera.tolist(), desk=self.side_eye.desk.tolist(), size=self.side_eye.size, bent=self.side_eye.bent))
        self.say(f"the whole arm has been turned on the desk by {abs(turn[0]):.0f} deg to its {'left' if turn[0] > 0 else 'right'} since its cameras were measured. That is put right now")

    def tick(self):
        """Once a second, while nothing else moves: what it holds would heat the gripper."""
        try:
            self.bus.is_connected or self.bus.connect(False)
            self.hands.grip.tick()
        except ConnectionError as e:  # a bumped cable
            print(f"Lost the arm, trying again: {e}")
            self.bus.disconnect(False)
        if self.out:  # its last clear look has to last
            if self.hands.clock.perf_counter() - self.out > IDLE and not self.halted:
                self.safely(self.fold)
        elif self.names and self.eye and not self.stowed:
            try:
                self.names.glance(im := self.camera(), self.eye)
                if len(self.views) > 9 and np.abs(self.hands.at() - self.hands.home).max() < 1:
                    threading.Thread(target=self.straighten, args=(self.eye, im.copy(), self.views), daemon=True).start()
                    self.views = []
                self.names.hand or self.memory.sees(self.names)
            except Exception as e:  # the camera, or a full graphics card: the next program says so too
                print(f"Can't look ahead: {e}")

    def leave(self):
        """The arm goes on holding. The clamp eases, since nobody watches its heat from here on."""
        try:
            skills.gripper.Gripper(self.bus).tick()
        finally:
            self.bus.disconnect(False)

    # --- what a program has ---

    def fold(self, back=False):
        """Back over its own base, with what it carries. After it ran into something, it works itself loose first."""
        self.begin("move out of the camera's way")
        h, self.out, self.stowed = self.hands, None, False
        if self.stuck and (not h.held or self.stuck > 1):
            h.run(h.loose())
        elif self.stuck and h.held.lifted:
            try:
                h.run(h.undo())
                self.say("It has put what it held back where it took it")
            except Refused as no:
                self.say(f"It lets go of what it holds: {no}")
                h.run(h.loose())
        elif h.holding() and not h.held.lifted:
            h.run(h.drop())
        self.home(back)
        self.stuck = 0

    def stow(self):
        """Folds the arm up over its own base, low, and leaves it so until the next program."""
        self.fold()
        self.hands.run(self.hands.go(PARK))
        self.stowed = True
        self.say("The arm is folded up, and stays so until the next order")

    def valid(self):
        """Is the last clear look at the desk still right? It is if the arm hasn't moved in the few seconds since, or if it is out over the desk, has touched nothing and nothing in sight has changed."""
        if self.names and self.looked[0] == self.hands.runs and time.monotonic() - self.looked[1] < 3:
            return True
        if not self.names or self.stuck or self.hands.held or self.hands.low < OVER - 20 or np.abs(self.hands.at() - self.hands.home).max() < 1:
            return False
        return not self.names.watch or self.names.watch.untouched()

    def home(self, back=False, seen=None):
        """Folds the arm away, but not while there is a hand in its reach. back: see Hands.park(). seen: only until it is up and all of that thing is in sight."""
        while True:
            try:
                way = until(lambda: seen and self.names.watch.sees(seen) and self.hands.tip()[2] > OVER - 20, self.hands.park(back))
                return self.hands.run(alongside(way, self.mind(None, None, -np.inf)))
            except Upset as why:
                self.upset(why)
                self.fresh(fold=False)

    def cool(self, grip=False):
        """grip: the jaws are about to close. Only then it matters how warm the gripper is: it may still go and look, and it has to get clear of what it has just let go of."""
        hot, C = max([t for t in self.bus.sync_read("Present_Temperature", num_retry=3).items() if grip or t[0] != "gripper"], key=lambda t: t[1])
        if C >= HOT:
            raise Refused(f"the {hot} servo is at {C} C. This goes on below {HOT}, and it cools by about 1 C in 40 s" + ". What needs no grip can be done now" * (hot == "gripper"))

    def aim(self, move, *points, shapes=(), then=""):
        """Shows on the page what it is going for, and with --ask waits until somebody lets it. then: see begin()."""
        if not self.eye:
            raise Refused("the camera isn't calibrated yet: calibrate() first")
        if self.names:
            self.memory.acted = self.memory.order
        if self.page:
            self.page.aim(self.last, points, shapes)
        if self.args.ask:
            self.click(f"Let it {move}")
        self.begin(move, then)

    def click(self, label):
        """Waits until somebody presses the green button. Or Stop: then nothing moves."""
        if self.page:
            self.begin("wait for you")
            pressed = self.page.button(label)
            while not pressed() and not self.hands.stopped and not self.hands.enough:
                time.sleep(.2)
                self.hands.grip.tick()
            self.page.offer = None
            if self.hands.enough and not pressed():
                raise Left

    def mm(self, pixel, high=0, wrist=False):
        """wrist: the pixel is in the last snap(wrist=True)."""
        return np.round((self.close if wrist else self.eye).place(pixel, high), 1)

    def carried(self):
        """The wrist's camera as an Eye, where it is now."""
        if not self.sits:
            raise Refused("nobody has worked out yet how the camera sits on the wrist")
        return eyes.carried(self.sits, self.hands.tip(), self.hands.turn(), self.eye.desk)

    def pixel(self, x, y, high=0, wrist=False):
        return np.round((self.close if wrist else self.eye).pixel([x, y, self.hands.high(x, y) + high]), 1)

    def pick(self, a, b, high, on=0, lift=True, gently=False):
        if on + high > 95:
            raise Refused(f"that is {on + high:.0f} mm tall. The arm comes in 80 mm over the desk, so it would knock it over")
        self.aim("pick" if lift else "grab", a, b)
        self.cool(grip=True)
        wide = self.hands.run(self.hands.pick(self.mm(a, on + high / 2), self.mm(b, on + high / 2), on, lift, top=on + high, gently=gently))
        self.say(f"pick: holding something about {wide:.0f} mm wide")
        return round(wide)

    def place(self, at, on=0, turn=None):
        self.aim("place", at)
        tip = self.hands.run(self.hands.place(self.mm(at, on), on, turn))
        early = ", because it came down on something early" if tip - on > 8 else ""
        self.say(f"place: let go with the fingertips {max(0, round(tip - on))} mm over the spot{early}")

    def quiet(self, looks=True):
        """twin.py's copies of the desk wait while the arm looks. Beside them a look took twice as long, and the arm stands still for that."""
        with contextlib.suppress(OSError):
            LOOKING.touch() if looks else LOOKING.unlink(missing_ok=True)

    def fresh(self, fold=True, then=""):
        """names.py, once it has seen the desk as it is now, without anybody's hand in the arm's reach. fold: with the arm out of the way. then: see begin()."""
        if fold and self.valid():
            return self.names
        self.begin("move out of the camera's way and look" if fold and np.abs(self.hands.at() - self.hands.home).max() > 1 else "look", then)
        if not self.eye:
            raise Refused("the camera isn't calibrated yet: calibrate() first")
        for i in range(100):
            if fold:
                self.home()
            else:
                self.hands.run(self.hands.rise())
            self.last = self.camera()
            self.quiet()
            if self.last.mean() < DARK:
                raise Refused("it is too dark to see the desk")
            self.names.look(self.last, self.eye)
            if fold:
                self.desk_alone = self.last  # with the arm out of the way
                self.looked = self.hands.runs, time.monotonic()
                if self.plain and not self.names.hand:
                    self.steady()
            if self.page:
                self.page.aim(self.last, [])  # what it aimed at before is over
            if self.sim or not self.names.hand:
                if fold:
                    self.memory.sees(self.names)
                    self.hands.low = -np.inf if self.hands.held else np.inf  # it may let go of that at any height
                self.quiet(False)
                return self.names
            if i == 0:
                self.say("There is a hand in the arm's reach: it waits until that is gone")
            self.wait(.3)
            self.calm()
        raise Refused("there is still a hand in the arm's reach")

    def mind(self, name, thing, up):
        """Runs alongside a move and asks the watcher all the while. Upset once there is a hand in the arm's reach, or that thing isn't where it lay. It ends when
        the fingers come down to `up` (mm over the desk): there they close or open, and a stop would leave them half way."""
        watch = self.names and self.names.watch
        if not watch:
            return
        if thing and not (thing.seen & self.names.shown).any():  # the watcher can't see that one
            name = None
        if isinstance(name, str):
            watch.follow(name, thing.seen)

        def high():
            """By the angles that the move itself has just read: asking the servos once more takes too long."""
            return self.hands.kin.fk(watch.joints())[0][2] > up + CLEAR
        while not high():  # it still has to come up from where it took the thing
            yield {}
        look = None
        while high():
            if why := watch.upset(name):
                raise Upset(why)
            if not look or look.done():  # SAM 3 is slower, but it knows a hand of which the watcher sees too little
                if look and look.result():
                    self.names.hand, self.names.im = True, None  # until a new look says that it has gone
                    raise Upset("there is a hand in the arm's reach")
                self.names.held = self.hands.tip() if self.hands.held else None
                look = self.looks.submit(self.names.reached, self.webcams[0].im)
            yield {}

    def upset(self, why):
        """After an Upset it waits until whoever it was is done. If SAM 3 sees no hand where the watcher did, only SAM 3 looks for hands for a while."""
        self.say(f"It stopped on the way, because {why}")
        if self.names.watch.hand:
            self.wait(.2)  # a real one is further in by then
            look = self.looks.submit(self.names.reached, self.webcams[0].im)
            while not look.done():
                self.wait(.03)
            if not look.result():
                self.names.watch.wrong()
                return self.say("That was no hand after all, so it went on")
        self.calm()

    def replan(self, why, plan, name):
        """After an Upset: goes on at once if a hand has only passed by. Otherwise it gets out of the way, but only as far as it has to, looks again and goes on."""
        self.upset(why)
        if not self.names.hand and self.names.watch.untouched(name):
            return plan()
        self.home(seen=name)
        try:
            self.fresh(fold=False)
            return plan()
        except Refused:  # it hides the other thing, or the free places
            self.fresh()
            return plan()

    def unload(self, *facts):
        """What it still holds, from the program before or because it couldn't put that where it should go: there, if a fact wants it so, or else out of the way."""
        if self.hands.holding():
            if not self.names.took:
                raise Refused("it is holding something that it didn't take by its name: put that down first")
            self.fresh(then=f"put down the {self.names.took.name}")
            for name, where, *there in facts:
                if isinstance(name, str) and self.names.one(name) == self.names.took.name:
                    with contextlib.suppress(Refused):
                        return self.put(where, there[0], None, *there[1:])
            self.put("at", self.room(100))

    def plan(self, name, at=None, then=None, turn=None):
        """names.plan(). If that thing lies beyond the picture of the desk's camera, or at its edge, the wrist's camera looks there first. But that can't tell how
        tall it is, so only if about() has: it could knock it over."""
        names = self.names
        if self.sits and names.size(name) and names.wide is None and names.cut(name, at):
            x, y = names.eye.place(at) if at is not None else next((t.at for t in names.things(name)), (300, 0))
            far, way = np.clip(np.hypot(x, y) - 65, 130, 230), np.radians(np.clip(np.degrees(np.arctan2(y, x)), 3 - self.hands.kin.hi[0], -3 - self.hands.kin.lo[0]))
            self.reach(far * np.cos(way), far * np.sin(way), 130)
            names.wider(self.still(), self.carried(), name)
        return names.plan(name, at, then, turn)

    def take(self, name, at=None):
        if self.hands.holding() and self.names.took.name == name:
            return self.say(f"take: it still holds the {name}")
        self.unload()
        for last in (False, False, True):
            self.fresh(then=f"take the {name}")
            todo = self.plan(name, at)
            try:
                return self.hold(todo, name, at)
            except Refused as why:
                if last or self.hands.holding():
                    raise
                self.say(f"{why}. Trying again")

    def hold(self, todo, name, at=None, then=None, turn=None):
        """Does what plan() came up with. Returns the spot for lay()."""
        while True:
            (a, b, up, spot), thing = todo, self.names.took.thing
            after = then and f"{down(*then)}, and look whether that is right"
            self.aim(f"take the {name}", self.pixel(*a), self.pixel(*b), shapes=[(name, self.names.line(thing.seen))], then=after)
            self.cool(grip=True)
            if self.args.ask and self.changed():  # while it waited for the button
                self.fresh()
                todo = self.plan(name, at, then, turn)
                continue
            closer = self.sits and thing.high > TALL and (lambda: self.names.closer(self.wrist(), self.carried(), name, thing))
            try:
                wide = self.hands.run(alongside(self.hands.pick(a, b, up, closer=None if self.names.took.lean else closer, lean=self.names.took.lean, stay=then is not None, top=thing.high, gently=bool(self.names.met.get(name, {}).get("soft"))), self.mind(name, thing, up)))
                break
            except Upset as why:
                todo = self.replan(why, lambda: self.plan(name, at, then, turn), name)
            except (Left, Stopped):
                if self.hands.held:  # already
                    self.learn(True)
                raise
            except Refused:
                self.learn(False)
                raise
        self.learn(True)
        held = [grip[-1] for grip in self.names.met[name]["grips"]]
        self.say(f"take: holding the {name} where it is about {wide:.0f} mm wide. It has held {sum(held)} of {len(held)} times so far")
        return spot

    def put(self, where, name, at=None, turn=None):
        if not self.hands.holding():
            raise Refused("it isn't holding anything")
        self.lay(self.names.spot(where, name, at, turn), where, name, at, turn)

    def lay(self, spot, where, name, at=None, turn=None, stay=False, then=""):
        while True:
            to, up, by = spot
            self.aim(down(where, name), self.pixel(*to), shapes=[("", self.names.line(self.names.landed(to, by)))], then=then)
            try:
                tip = self.hands.run(alongside(self.hands.place(to, up, by, stay), self.mind(name, self.names.find(name, at, where == "on"), up)))
                break
            except Upset as why:
                spot = self.replan(why, lambda: self.names.spot(where, name, at, turn), name)
            except Refused:  # it lost it on the way
                self.learn(False)
                raise
        self.near = self.pixel(*to)
        self.memory.puts(landed := self.names.landed(to, by))
        self.names.pointed[self.names.took.name] = landed
        self.say(f"put: let go of it {where} the {name}" + f", turned by {by:.0f} deg" * bool(by) + ", but it came down on something early" * bool(tip > up + 8))

    def find(self, name):
        names = self.fresh()
        return [names.pixel(t.at) for t in names.things(name)]

    def lies(self, name, where, other, turn=None):
        return self.fresh().so(name, where, other, turn)

    def room(self, wide, x=220, y=0):
        return self.fresh().room(wide, x, y)

    def move(self, name, where, other, turn=None, at=None):
        """turn: the direction it should lie along then, see Thing.way(). at: the pixel that the first thing is near, for when there are several like it."""
        if self.hands.holding():  # because somebody stopped the program before, say
            return self.job((name, where, other, turn))
        for last in (False, False, True):
            self.fresh(then=f"take the {name}")
            todo = self.plan(name, at, (where, other), turn)
            try:
                self.carry(todo, name, where, other, turn, at)
                at = self.near
                if self.fresh(then="try again, if that isn't right").so(name, where, other, turn, at):
                    return self.say(f"move: in a new picture the {name} lies {where} the {other}")
                why = Refused(f"move: in a new picture the {name} doesn't lie {where} the {other}" + " like that" * (turn is not None))
            except Refused as no:
                why = no
            if last or self.hands.holding():
                raise why
            self.say(f"{why}. Trying again")

    def carry(self, todo, name, where, other, turn=None, at=None):
        self.lay(self.hold(todo, name, at, (where, other), turn), where, other, turn=turn, stay=True, then="look whether that is right")

    def job(self, *facts, keep=0):
        """Sees to it that they are all so, and that they stay so for `keep` minutes: whenever somebody has changed something on the desk, it looks again. A fact
        is what move() takes, or two functions: whether it is so, and what makes it so."""
        clock = self.hands.clock.perf_counter
        end = clock() + 60 * keep
        while True:
            patience = np.inf
            try:
                self.unload(*facts)
                if not facts:
                    return self.say("job: there is nothing left to do")
                self.make(facts)
            except Refused as no:
                if not keep:
                    raise
                self.say(f"{no}. It tries again soon")  # somebody may be using it
                self.last, patience = self.camera(), 10  # or it would take itself for a change
            if not self.news(min(patience, end - clock()), "put right whatever somebody changes") and clock() >= end:
                return

    def make(self, facts):
        """Goes round until they are all so in the same picture, whatever happens in between: a move can undo another one, and so can a person."""
        tries, aside, just = [0] * len(facts), set(), None
        while wrong := self.wrong(facts, just) or self.wrong(facts):
            # one that can't be done yet may have to wait for another, and if they all wait, one has to get out of the way
            for (i, at), away in [(w, False) for w in sorted(wrong, key=lambda w: tries[w[0]])] + [(w, True) for w in wrong if len(wrong) > 1 and w[0] not in aside and w[1]]:
                name, *rest = facts[i]
                try:
                    if callable(name):
                        rest[0]()
                    else:
                        self.go_on(self.names.one(name), *(("away from", at) if away else rest), at=at)
                    just = i
                    break
                except Refused as no:
                    why = no
                    if self.hands.holding():
                        raise
                    self.say(f"{no}. Something else first")
            else:
                if just is None:
                    raise why
                just = None  # the arm may have hidden a free place
                continue
            tries[i] += 1
            aside |= {i} if away else set()
            single = callable(name) or self.names.one(name) == name
            if single and not away:  # it was moved for that, but nobody has looked yet: for the live page that is None
                self.facts = [[fact, None if n == i else so] for n, (fact, so) in enumerate(self.facts, len(facts) - len(self.facts))]
            if tries[i] > (3 if single else 12):
                raise Refused(f"job: that doesn't stay so: {facts[i]}")
        self.say(f"job: all {len(facts)} are so{' already' * (not any(tries))}, in one picture")

    def wrong(self, facts, just=None):
        """[(which fact isn't so, the pixel of what lies wrong, or None if it can't tell)], from home. just: the one that it has seen to a moment ago. Then the arm
        needn't fold back in between: it looks from where it is, and leaves out that one and all that it may hide."""
        if just is None:
            wrong = [(i, at) for i, f in enumerate(facts) for at in ([None] * (not f[0]()) if callable(f[0]) else self.fresh(then="move what isn't right yet").wrong(*f))]
            says = ["a check of its own" if callable(f[0]) else f"{f[0]} {f[1]} the {f[2]}" if isinstance(f[2], str) else f"{f[0]} in its place" for f in facts]
            was, now = dict(self.facts), [[fact, i not in dict(wrong)] for i, fact in enumerate(says)]
            same = "a check of", *(f"{f[0]} " for f in facts)
            self.facts = [f for f in self.facts if not f[0].startswith(same)] + now  # the live page ticks them off, after what the program has seen to before
            for fact, so in now:
                if not so and was.get(fact, False) is not False:  # None: moved since the last look
                    self.say(f"job: not so any more: {fact}. It puts that right" if was[fact] else f"job: not so yet: {fact}. Trying again")
            return wrong
        names = self.fresh(fold=False, then="look once more from out of the way")
        return [(i, at) for i, f in enumerate(facts) if i != just and not callable(f[0]) for at in names.wrong(*f) if at is not None and not names.hides(f[0], at) and not names.hides(f[2])]

    def go_on(self, name, where, other, turn=None, at=None):
        """move(), but at first by the last look, and without another one at the end: job() looks anyway."""
        todo = self.plan(name, at, (where, other), turn)
        try:
            self.carry(todo, name, where, other, turn, at)
        except Refused as no:
            if self.hands.holding():
                raise
            self.say(f"{no}. Trying again")
            self.move(name, where, other, turn, at)

    def back(self, what=None, minutes=None):
        self.memory.back(self, what, minutes)

    def moved(self, what=None):
        self.say(self.memory.tells(self.fresh(), what))

    def practice(self, name):
        """Takes it and puts it elsewhere, each time turned another way, until that has worked three times in a row. So it finds out which grips hold."""
        for turn in (0, 60, 120, 30, 90, 150):
            where = self.names.pixel(self.fresh().find(name).at)
            try:
                self.move(name, "away from", where, turn)
            except Refused as no:
                if self.hands.holding():
                    raise
                self.say(f"{no}. Another way")
            held = [grip[-1] for grip in self.names.met.get(name, {}).get("grips", [])]
            if held[-3:] == [True] * 3:
                return self.say(f"practice: it can handle the {name} now. It has held {sum(held)} of {len(held)} times")
        raise Refused(f"practice: it can't handle the {name} yet, it has held {sum(held)} of {len(held)} times")

    def known(self):
        """All that it takes for true about the things right now, by number, and what the jaws hold as "held"."""
        held = {"held": self.desk.held[0] | dict(stands=bool(self.desk.held[0].get("up")))} if self.desk.held else {}
        return {n: dict(t) for n, t in [*self.desk.things.items()]} | held

    def kept(self, skill):
        """A move from an earlier program. For the live page it is a fact once it is through. Whether that is so it checks itself if the move says what it gives: see learn.py."""
        needs, gives, nears = learn.promises(skill.__doc__, ("needs", "gives", "nears"))

        @functools.wraps(skill)
        def run(*args, **kwargs):
            facts, went, before = self.facts, False, self.known() if gives else {}
            (given := inspect.signature(skill).bind(*args, **kwargs)).apply_defaults()
            if needs and not learn.so(needs, given.arguments, before, before):
                raise Refused(f"{skill.__name__}() isn't for that. It needs {needs}")
            try:
                got = skill(*args, **kwargs)
                went = got is not False
                if gives and not (went := learn.so(gives, given.arguments, self.known(), before, got)):
                    self.say(f"{skill.__name__}() should have given {gives}, and by the list that isn't so")
            except (Stopped, Left, ConnectionError):  # that says nothing about the move
                went = None
                raise
            finally:
                if nears:
                    self.near = learn.worth(nears, given.arguments, self.known(), before)
                self.trials.append((skill.__name__, went, bool(gives) and learn.so(gives, given.arguments, before, before)))
            named = ", ".join(a for a in args if isinstance(a, str))
            self.facts = facts + [[f"{skill.__name__.replace('_', ' ')} {named}".strip(), True if {"look", "watch"} & {*self.steps[-1][1].split()} else None]]
            return got
        return run

    def code(self, skill):
        """The source of a function that a program has defined, or of a move that it knows."""
        kept, acts = self.moves / f"{skill.__name__}.py", definitions((HERE / "acts.py").read_text("utf-8"))
        if skill.__name__ not in self.defined | acts and not kept.exists():
            raise Refused(f"there is no source of {skill.__name__}(): it is built in")
        return self.defined.get(skill.__name__) or (kept.read_text("utf-8") if kept.exists() else acts[skill.__name__])

    def change(self, skill, old, new):
        """The same with another piece in place of one. A move that it knows stays as it was in its file, until keep()."""
        if (times := self.code(skill).count(old)) != 1:
            raise Refused(f"change: that piece is in {skill.__name__}() {times} times, not once")
        self.defined[skill.__name__] = code = self.code(skill).replace(old, new)
        exec(compile(code, skill.__name__, "exec"), self.world)

    def keep(self, skill):
        source = {name: code for name, code in self.defined.items() if "def " in code}
        if skill.__name__ not in source or not skill.__doc__:
            raise Refused("keep() is for a function that you have written or changed, with a line that says what it does")
        needs = lambda f: [p.name for p in inspect.signature(f).parameters.values() if p.default is p.empty]
        if callable(known := self.given.get(skill.__name__)) and needs(known) != needs(skill):  # once it lost a move for dominoes to one for cups in that way
            raise Refused(f"keep: there is another {skill.__name__}({', '.join(needs(known))}) already: {' '.join((known.__doc__ or '').split())[:160].rstrip('.')}. Give yours a name of its own")
        exec(source[skill.__name__], alone := dict(self.given))  # as all later programs will
        if lost := {i.argval for i in dis.get_instructions(skill) if i.opname == "LOAD_GLOBAL" and i.argval in skill.__globals__ and i.argval not in alone}:
            raise Refused(f"keep: a later program won't have {', '.join(sorted(lost))}: put that into the function")
        store(self.moves / f"{skill.__name__}.py", source[skill.__name__])
        del self.defined[skill.__name__]  # from now on it is one of the moves
        self.given[skill.__name__] = skill  # also for what this program keeps next
        self.say(f"keep: it knows {skill.__name__} from now on: {skill.__doc__}")

    def about(self, name, note, size=None, soft=None):
        known = self.names.met.setdefault(name, {})
        known.update(note=note, size=size or known.get("size"), soft=known.get("soft", False) if soft is None else soft)
        save(self.things, self.names.met)
        self.say(f"about: it remembers the {name}: {note}")

    def called(self, name, at):
        self.fresh().called(name, at)
        save(self.things, self.names.met)
        self.say(f"called: that is the {name} from now on")

    def learn(self, held):
        self.names.learn(held)
        self.memory.takes(self.names, held)
        save(self.things, self.names.met)

    def outline(self, name, at=None, wrist=False):
        thing = self.names.close(self.still(), self.carried(), name, self.hands.tip()[:2]) if wrist else self.fresh().find(name, at)
        return thing.outline()

    def outlines(self, name, wrist=False):
        if not wrist:
            return sorted([t.outline() for t in self.fresh().things(name)], key=lambda o: np.hypot(o["x"], o["y"]))
        im, self.close = self.still(), self.carried()
        return self.names.round(im, self.close, name)

    def closer(self, thing):
        """The same thing, but where it is by the wrist's camera from right before the grip. Seen from elsewhere it was up to 1 cm off: the camera sits a little askew on the wrist,
        and that shows more the further away it is. Unchanged if it isn't all in the picture."""
        self.begin("look closely")
        im, eye = self.still(), self.carried()
        if thing.get("stands"):
            parts = (thing.get("parts") or [("square", thing["wide"], thing["high"], thing["long"])])[::-1 if thing.get("top") == "down" else 1]
            at, shared = max((eyes.fitted(eye, f["outline"], (thing["x"], thing["y"]), parts) for f in self.names.all_round(im, eye)), key=lambda found: found[1], default=(0, 0))
            return thing | dict(x=float(at[0]), y=float(at[1])) if shared > .75 else thing
        near = [f for f in (raised(f, eye, thing.get("foot", 0)) for f in self.names.all_round(im, eye)) if f["whole"] and np.hypot(f["x"] - thing["x"], f["y"] - thing["y"]) < max(18, thing["wide"] / 2) and abs(f["long"] - thing["long"]) + abs(f["wide"] - thing["wide"]) < 10]
        if not near:
            return thing
        f = min(near, key=lambda f: np.hypot(f["x"] - thing["x"], f["y"] - thing["y"]))
        return thing | dict(x=f["x"], y=f["y"], turn=thing["turn"] + (f["turn"] - thing["turn"] + 90) % 180 - 90)

    def bare(self, places):
        return self.names.bare_at(self.still(), self.carried(), places)

    def tall(self, x, y):
        return self.names.tall(x, y)

    def survey(self, wrist=True):
        """Puts the list of what lies on the desk right, by the wrist's camera from where it is, or by the one above the desk with the arm out of the way."""
        gone = {}
        if self.turn is not None:
            self.right()
        if wrist:
            self.begin("look closely")
            self.quiet()
            im, eye = self.still(), self.carried()
            found, bare = [f for f in self.names.all_round(im, eye) if not self.opens(f)], lambda places: self.names.bare_at(im, eye, places)  # of a cup it only sees a part, but its rim
            found += [t | dict(x=at[0], y=at[1]) for t in self.desk.things.values() if t.get("open") and (at := self.rim(eye, t["x"], t["y"], t["wide"], t["high"], im))]
        else:
            self.hands.low = -np.inf  # or fresh() takes the last picture, with the arm in it
            names = self.fresh()
            self.quiet()
            eye, found, bare = self.eye, names.all_round(self.last, self.eye), names.bare_now
            there = {n: self.settle(n, 120) for n, t in [*self.desk.things.items()] if any(t.get(k) for k in ("open", "tipped", "hollow"))}
            known = {id(self.desk.things[n]) for n, is_there in there.items() if is_there}
            for n in [n for n, is_there in there.items() if is_there is False]:  # it has been moved since somebody has said where it is
                self.desk.things[n].pop("told", None)
            rims = []
            for f in sorted(filter(self.opens, found), key=lambda f: not f["whole"]):  # its rim seems to be further away than its foot, so that says best where it is
                high, wide, long = sorted(names.size(f["name"]) or ()) or (max(f["high"], min(.9 * f["wide"], 90)), f["wide"], f["wide"])  # one that it doesn't know is about as high as it is wide
                if long - wide > wide - high:  # its two sides that are alike are the short ones: a tall glass
                    high, wide, long = long, high, wide
                was = next((t for t in self.desk.things.values() if t.get("open") and t["name"] == f["name"] and np.hypot(t["x"] - f["x"], t["y"] - f["y"]) < 50), f)
                at = (was["x"], was["y"]) if id(was) in known else self.ring(was["x"], was["y"], wide, high)
                if at and any(np.hypot(at[0] - x, at[1] - y) < wide / 2 for x, y in rims):  # that is another one's, so this isn't one: a bottle at the edge of the picture was taken for a cup
                    at = None
                rims += [at] if at else []
                f |= dict(x=at[0] if at else f["x"], y=at[1] if at else f["y"], long=long, wide=wide, high=high, open=True, rim=bool(at))
            rims, known = {f["name"] for f in found if f.get("rim")}, {t["name"] for t in self.desk.things.values() if t.get("open")}
            found = [f for f in found if not f.get("open") or f["rim"] or f["name"] not in rims and (f["whole"] or f["name"] not in known)]  # with the arm in front of the cup, the arm's own foot was taken for one
            for n, t in [*self.desk.things.items()]:  # clear plastic is overlooked now and then, so it is only gone if its rim isn't there either
                if t.get("open") and not t.get("by_word") and id(t) not in known and t["name"] not in {f["name"] for f in found} and bare([(t["x"], t["y"])])[0] and not self.ring(t["x"], t["y"], t["wide"], t["high"]):
                    gone[n] = self.desk.things.pop(n)
        if self.hands.holding():  # what it holds is in the picture, too, and doesn't lie there
            x, y = eye.place(eye.pixel(self.hands.grasp(arm.read_arm(self.bus))[0]))
            found = [f for f in found if cv2.pointPolygonTest(cv2.boxPoints(box(f, 5)), (float(x), float(y)), False) < 0]
        for f in found:
            if (made := self.names.met.get(f["name"], {})).get("parts") and f["whole"]:  # somebody has said what such a thing is like, and knows that better than a look
                f |= dict(zip(("long", "wide", "high"), sorted(made["size"], reverse=True)), parts=made["parts"])
        went = [*self.desk.went]
        shown = self.eye if not wrist else eye
        for p in self.spots:
            u, v = shown.pixel([*p, 0.])
            if np.hypot(*np.subtract(p, eye.place(np.array(eye.size) / 2))) < SEES if wrist else 30 < u < shown.size[0] - 30 and 30 < v < shown.size[1] - 30:
                self.spots[p] = time.monotonic()
        before = {*self.desk.things}
        now, middle = self.hands.clock.perf_counter(), eye.place(np.array(eye.size) / 2) if wrist else np.zeros(2)
        well = lambda f: f["whole"] and np.hypot(*np.subtract((f["x"], f["y"]), middle)) < (130 if wrist else 300)  # mm: nearer to its edge a picture is up to 2 cm off
        self.desk.saw([f | dict(near=wrist, well=well(f) and now) for f in found if OWN < np.hypot(f["x"], f["y"]) < FAR], bare, eye)
        if not wrist:
            for n in [n for n, t in [*self.desk.things.items()] if n not in before and t.get("open")]:
                self.settle(n)
            for n, t in gone.items():  # or it only stands somewhere else, and was overlooked there
                self.desk.things[n] = t
                if not self.settle(n, 400):
                    del self.desk.things[n]
            if all(self.settle(n) for n, t in [*self.desk.things.items()] if any(t.get(k) for k in ("open", "tipped", "hollow", "by_word"))):  # one that is somewhere else would get into the empty scene
                self.scenery()
        for t in self.desk.things.values():
            if t.get("stands") and not t.get("open") and not t.get("hollow") and t["high"] > 15 and (at := self.stands_at(t)):
                t |= dict(x=at[0], y=at[1])
        self.quiet(False)
        if went != [*self.desk.went]:
            self.save_eye()

    def standing(self):
        """What the hand could knock over, for Hands.knocks(), and how large that is what it holds."""
        now = [*self.desk.things.items()]
        things = {n: block(t, self.hands.high(t["x"], t["y"])) for n, t in now if (t.get("open") or t.get("stands")) and not t.get("inhand")}
        if self.hands.held and self.desk.held:
            t = self.desk.held[0]
            return things, ((t["wide"], t["long"]) if abs(t["rel"] % 180 - 90) < 45 else (t["long"], t["wide"])) + (t["high"], t["off"][1])
        for _, t in now if self.hands.held else ():  # a move is still at it, and says only at its end that it holds something
            if t.get("inhand") and not any(t.get(k) for k in ("open", "tipped", "hollow")):
                at, turn = t["inhand"]
                return things, (*np.abs(turn) @ (t["long"], t["wide"], t["high"]), at[1])
        return things, None

    def passes(self, q):
        """Ten times a second as the arm moves: what the hand, or what it holds, comes within 1 cm of may lie elsewhere from then on, and so may what touches that. A look has to show it again."""
        x, y, z = self.hands.kin.fk(q)[0]
        if z > 140:
            return
        if self.names and self.names.watch and self.names.watch.hand:
            for t in [*self.desk.things.values()]:
                t.pop("well", None)
        load = self.standing()[1]
        for t in [t for t in [*self.desk.things.values()] if t.get("well")]:
            if self.hands.around.near(q, max(0, self.hands.width()), [block(t, self.hands.high(t["x"], t["y"]))], None if t.get("open") and np.hypot(x - t["x"], y - t["y"]) < t["wide"] / 2 else load)[0] < 10:
                for o in [*self.desk.things.values()]:
                    if o is t or cv2.rotatedRectangleIntersection(box(t, 10), box(o))[0]:
                        o.pop("well", None)

    def opens(self, f):
        return bool(f["name"]) and not OPEN.isdisjoint(f["name"].split())

    def named(self, x, y, name):
        """What lies there is called that, whatever it looked like so far. By the wrist's camera, from where it is."""
        im, eye = self.still(), self.carried()
        try:
            with self.names.other(im, eye):
                self.names.called(name, eye.pixel([x, y, self.hands.high(x, y) + 6]))
        except Refused:
            pass  # by_word() has it then

    def mend(self, program):
        """Puts the list right while the arm may be at something else. Returns what that has said."""
        said, world = [], dict(self.world if hasattr(self, "world") else dict(desk=self.desk, np=np))  # its own names: the arm's program goes on with its own
        world["print"] = lambda *what, **how: said.append(" ".join(map(str, what)))
        self.desk.ever |= self.desk.things
        try:
            exec(compile(program, "list", "exec"), world)
        except Exception as no:
            said.append(repr(no))
        return "\n".join(said)

    def unseen(self):
        """Places (x, y) that see() could show, and around which nothing has been looked at in the last ten minutes. Up to three, those first that would show most."""
        left, out = [np.array(pol) for pol, when in self.spots.items() if time.monotonic() - when > 600], []
        while left and len(out) < 3:
            best = max(left, key=lambda p: sum(np.hypot(*(p - q)) < SEES for q in left))
            if sum(np.hypot(*(best - q)) < SEES for q in left) < 3:
                break
            out.append(tuple(int(v) for v in best))
            left = [q for q in left if np.hypot(*(best - q)) >= SEES]
        return out

    def by_word(self, x, y, name, stands=False):
        """The brain sees a thing there that the cameras don't make out. So it is on the list as it says, until they do, or the brain takes it off. Returns its number."""
        if self.opens(dict(name=name)):
            return self.tips(name, x, y, None)[0]
        high, wide, long = sorted((self.names and self.names.size(name)) or (25, 25, 25))
        t = dict(name=name, x=float(x), y=float(y), turn=0., long=long, wide=wide, high=high, whole=True, sure=1., beside=[], by_word=True)
        return self.desk.add(t | upright(t) if stands else t, again=True)

    def tips(self, name, x, y, way):
        """The brain has seen that an open thing of that name lies there on its side, and where its open end points (deg), or that it is upside down ("down"), or stands again (None). Returns its number, and
        whether its place is measured."""
        things = self.desk.things
        words = {*name.split()}
        same = [n for n, t in things.items() if t["name"] and any(t.get(k) for k in ("open", "tipped", "hollow"))  # a clear cup is the clear plastic cup, but no paper cup, unless it stands right there
                and (words <= (its := {*t["name"].split()}) or its <= words or words & its and np.hypot(t["x"] - x, t["y"] - y) < t["wide"])]
        n = min(same, key=lambda n: np.hypot(things[n]["x"] - x, things[n]["y"] - y), default=None)
        if n is None:
            high, wide, _ = sorted(self.names.size(name) or (77, 91, 91))
            n = self.desk.add(dict(name=name, long=wide, wide=wide, high=high, turn=0., open=True, whole=True, sure=1., beside=[], holds=0, shows=[]), again=True)
        things[n] |= dict(x=float(x), y=float(y))
        rested(things[n], way)
        measured = self.settle(n, 60, told=True)
        if not measured and way is None and (at := self.ring(x, y, things[n]["wide"], things[n]["high"])):  # by its rim, to some mm
            things[n] |= dict(x=at[0], y=at[1])
        things[n]["told"] = {k: things[n][k] for k in ("x", "y", "long")}
        things[n]["by_word"] = not measured
        return n, measured

    def upright(self, o):
        """How high its servos say that the level hand is (mm) as something that it holds upright just stands on the desk: 41.5 mm or half its length, or o["grip"], and some more, because the
        hand hangs 8 mm lower than they say. Any lower the arm leans on it, and springs down by all of that as the jaws open. But long
        things sit up to 15 mm nearer to their foot in the jaws than it thinks, and then they would hang in the air: so what is thick, and doesn't tip over from being leant on, goes lower."""
        return o.get("grip", max(o["long"] / 2, 41.5)) + EASED - (o["high"] / 3 if o["high"] > 15 else 0)

    def leans(self, wide, high, there=None):
        """How far the top of what it holds upright leans towards the arm (deg), by the camera at the side. wide, high: how large that is across the way out from the arm and
        along it (mm). there: (x, y, how tall) of something that stands by itself. None if that can't be told. Without such a camera it says what was wanted."""
        if not self.side_eye:
            return None if there else self.desk.held[0]["up"]["lean"]
        if there:
            x, y, z = there
            t = next((t for t in [*self.desk.things.values()] if t.get("stands") and np.hypot(t["x"] - x, t["y"] - y) < 25), {})
            upside_down = t.get("top") == "down"
        else:
            ((x, y, z), turn), t = self.hands.grasp(arm.read_arm(self.bus)), self.desk.held[0]
            upside_down = "inhand" in t and turn.apply(np.array(t["inhand"][1])[:, 0])[2] < 0
        parts = (t.get("parts") or [("square", wide, high, z if there else t["long"])])[::-1 if upside_down else 1]
        room = (26, 26) if there else self.room_to_lean(x, y, wide, high, t["long"])
        x, y = np.array([x, y]) * (1 + (self.desk.astray() / 2 - .65 * max(p[2] for p in parts)) / np.hypot(x, y))  # its own middle is that far behind the fingertips, which reached down beside it to the desk as it lay. The other half of astray() is that, too
        sight = np.subtract((x, y), self.side_eye.at[:2])
        if not there and abs(sight @ (x, y)) > .75 * np.hypot(*sight) * np.hypot(x, y):  # it looks at it half from the front there. For whether it stands that's enough
            return None
        u, v = self.side_eye.pixel((x, y, self.hands.high(x, y)))
        if not (0 < u < WIDTH and 0 < v < HEIGHT):
            return None
        self.begin("look from the side")
        pictures = []
        for _ in range(2):
            self.wait(.2)  # the first one has to be from now, not from when it still moved
            try:
                pictures.append(self.side.now())
            except OSError:  # it has stopped
                return None
        if there:
            deg, sure = eyes.lean(pictures, self.side_eye, (x, y), parts)
        else:  # where its foot is nobody knows to the mm, and some mm off it can take its neighbour's edges for its own
            way = np.array([x, y]) / np.hypot(x, y)
            deg, sure = sorted(eyes.lean(pictures, self.side_eye, np.array([x, y]) + mm * way, parts, z - self.hands.high(x, y), room) for mm in (-6, 0, 6))[1]
        return deg if sure > (1.3 if there else 1.15) or there and abs(deg) > 8 else None  # on 59 films of dominoes in its jaws that said something about 53, and nine in
        # ten of those were within 3 deg. Of those it had let go it knew 33 of 35 that stood, and took none of 18 that fell for one: where nothing stands it finds edges far from upright

    def room_to_lean(self, x, y, wide, high, long):
        """How far the top of something that the hand holds upright there can lean before it touches what stands beside it: away from the arm, and towards it (deg)."""
        way, room = np.array([x, y]) / np.hypot(x, y), [26, 26]
        for o in self.desk.things.values():
            if o.get("stands") and not o.get("inhand"):
                off = np.array([o["x"], o["y"]]) * (1 - self.desk.astray() / np.hypot(o["x"], o["y"])) - (x, y)  # as the hand would have it
                along, thick = off @ way, min(o["wide"], o["high"])
                if abs(off[1] * way[0] - off[0] * way[1]) < (wide + max(o["wide"], o["high"])) / 2:
                    gap = max(abs(along) - (high + thick) / 2, 0) + 3  # the list has it some mm off
                    k = int(along < 0)
                    room[k] = min(room[k], float(np.degrees(np.arcsin(min(1, gap / long)))))
        return room

    def stands_at(self, t):
        """Where something thick that stands really is, by its outline in both cameras that stay where they are, or None. The wrist's had a bottle 11 mm nearer than it was: that made the
        fingertips close beside its middle, and it slipped out and fell."""
        views, parts = [], (t.get("parts") or [("square", t["wide"], t["high"], t["long"])])[::-1 if t.get("top") == "down" else 1]
        for eye, now in ((self.eye, self.camera), (self.side_eye, self.side and self.side.now)):
            if not eye or not now:
                return None
            line, hides = eyes.outline(eye, t["x"], t["y"], parts)[0], self.shape.shape(eye, [self.hands.at()], self.hands.held)
            if ((line < 6) | (line > np.array(eye.size) - 7)).any(1).mean() > .3 or (cv2.remap(hides, np.float32(line * hides.shape[1] / eye.size[0])[:, None], None, cv2.INTER_NEAREST) > 0).mean() > .2:
                return None  # too much of it is outside the picture, or the arm is in front of it
            try:
                views.append((eye, now()))
            except OSError:  # that camera has stopped
                return None
        at, sure = eyes.place(views, (t["x"], t["y"]), parts)
        return at.tolist() if sure > 1.25 else None

    def away(self, c):
        """Is the hand out of the way of what it has let go of? Only then one sees what has come of that, and as it leaves it may still drag it along."""
        return not c["hand"] or time.time() - c["when"] > 4 or np.linalg.norm(self.seer.fk(self.past[-1][1])[0] - c["hand"]) > 60

    def glance(self):
        """What it believes and does, and the newest pictures with that drawn on them. For another thread: it asks neither the servos nor the arm's own maths."""
        when, self.glanced = self.taken(), time.time()
        said = dict(orders=self.orders, stopped=self.halted, desk=self.desk.text() + (f"\nNobody has looked lately at what lies around {', '.join(map(str, places))}. see() there shows it" if (places := self.unseen()) else ""), learnt=self.notebook(), holds=(" and ".join((t["name"] or "something") + ", upright on the desk" * bool(t.get("up")) for t in self.desk.held) or "something") * bool(self.hands.held), said=[*self.said], claims=[c for c in self.claims if self.away(c)])
        q, self.seer.offsets = min([*self.past], key=lambda p: abs(p[0] - when))[1], self.hands.kin.offsets
        tip = self.seer.fk(q)[0].copy()
        wrist = eyes.carried(self.sits, tip, self.seer.d.xmat[self.seer.gripper].reshape(3, 3).copy(), self.eye.desk)
        shots = self.shots()
        shots[1] = self.under(shots[1], wrist, tip)
        views = [(im, eye) for im, eye in zip(shots, (self.eye, wrist, None)) if im is not None]
        near = [im for im in [self.side_eye and eyes.close_up(shots[2], self.side_eye, tip)] if im is not None]
        return [json.dumps(said), *[jpeg(cv2.resize(self.desk.draw(im, eye) if eye else im, (768, 432), interpolation=cv2.INTER_AREA), 80) for im, eye in views], *[jpeg(im, 85) for im in near]]

    def under(self, im, eye, tip):
        """The wrist's picture with a red cross on the spot of the desk that is right under the middle between the fingertips: from beside the hand they seem to be over another one."""
        x, y, _ = tip + (self.apart / 2 + FINGER) * self.seer.d.xmat[self.seer.gripper].reshape(3, 3)[:, 0]
        p = np.array([x, y, self.hands.high(x, y)])
        if im is not None and (p - eye.at) @ eye.R[:, 2] > 30 and (np.abs(eye.pixel(p) - np.array(eye.size) / 2) < np.array(eye.size) / 2).all():
            cv2.drawMarker(im := im.copy(), tuple(map(int, eye.pixel(p))), (0, 0, 255), cv2.MARKER_CROSS, 60, 4)
        return im

    def film(self):
        while True:
            self.reel.append((time.monotonic(), [im is not None and im is not False and cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1] for im in self.shots()]))
            time.sleep(.1)

    def replay(self):
        """How the last act() went: [what the sheets are, *sheets], see eyes.sheet(). Around the last time in it that the jaws closed on something and that they let go, by
        the cameras at the side and on the wrist, or else all through it, by the one above the desk and the one at the side."""
        began, ended = self.played
        reel = [(t, ims) for t, ims in [*self.reel] if began <= t <= ended]
        last = {what: t for t, what in self.hands.moments}
        shows = [(f"as the jaws {'closed' if what == 'closed' else 'let go'}", [t + s for s in REPLAY], t, (2, 1)) for what, t in last.items()] or [("all through it", np.linspace(began, ended, 6), began, (0, 2))]
        out = []
        for what, times, zero, cameras in shows:
            for k in cameras if reel else ():
                seen = [min(reel, key=lambda r: abs(r[0] - t)) for t in times]
                if all(len(ims) > k and ims[k] is not False for _, ims in seen):
                    out.append((f"{what}, by the camera {('above the desk', 'on the wrist', 'at the side')[k]}", jpeg(eyes.sheet([cv2.imdecode(ims[k], 1) for _, ims in seen], [t - zero for t, _ in seen], near=k == 2), 85)))
        return [json.dumps([what for what, _ in out]), *[im for _, im in out]]

    def notebook(self, write=(), strike=()):
        """What brain.py has learnt so far, also on other days, as numbered lines. write: more of them. strike: the numbers of those that go."""
        file = self.things.with_name("notebook.txt")
        lines = file.read_text("utf-8").splitlines() if file.exists() else []
        if write or strike:
            lines = [*dict.fromkeys([line for i, line in enumerate(lines) if i + 1 not in strike] + [" ".join(line.split()) for line in write])]
            file.write_text("\n".join(lines), "utf-8")
        return "\n".join(f"{i + 1}. {line}" for i, line in enumerate(lines))

    def remember(self):
        while True:
            self.past.append((time.monotonic(), [self.heard["Present_Position"][j] for j in arm.ARM]))
            time.sleep(.02)

    def taken(self):
        """When the wrist's newest picture was taken."""
        return self.webcams[1].at - BEHIND if any(self.webcams) else time.monotonic()

    def shots(self):
        """The newest picture of each camera: above the desk, on the wrist, and at the side."""
        return [w.im if w else None for w in (*self.webcams, self.side)]

    def scenes(self):
        """The two cameras beside the arm: [(the Eye, its empty scene, what gives the newest picture)]."""
        return [(self.eye, self.plain, self.webcams[0].now), *[(self.side_eye, self.plain_side, self.side and self.side.now)] * bool(self.side_eye and self.side)]

    def pictures(self, many=5):
        """So many pictures from each of these, one after the other: something clear shows less than the noise of one, but well in their mean."""
        shots = []
        for _ in range(many):
            shots.append([now() for *_, now in self.scenes()])
            self.wait(.034)
        return [*zip(*shots)]

    def hidden(self, eye, but=None):
        """Where in a picture from there the arm is, or something on the list that is sure, except that number."""
        m = cv2.resize(self.shape.shape(eye, [self.hands.at()], self.hands.held), tuple(eye.size), interpolation=cv2.INTER_NEAREST)
        m = cv2.dilate(np.uint8(m > 0), np.ones((15, 15), np.uint8))
        for n, t in [*self.desk.things.items()]:
            sure = t.get("open") or t["whole"] and t["name"] and t.get("sure", 1) > .8 and max(t["long"], t["wide"]) < 70  # or one cup is taken for the other
            if t.get("open") and n != but and eye is self.eye and t.get("outline") and not self.names.size(t["name"]):  # its shape is only a guess, but what the last look saw of it isn't
                cv2.drawContours(m, [np.int32(t["outline"])], -1, 1, cv2.FILLED)
                cv2.drawContours(m, [np.int32(t["outline"])], -1, 1, 15)
            elif n != but and sure and not t.get("inhand") and (p := seen(t, eye)) is not None:
                cv2.fillConvexPoly(m, p, 1)
        return m > 0

    def alone(self, eye):
        """Where a picture from there shows nothing but the empty scene, by the list, and from above also by the last look. Clear plastic is mostly overlooked."""
        m = np.zeros(tuple(eye.size)[::-1], np.uint8)
        for t in [*self.desk.things.values()]:
            if (p := seen(t, eye)) is not None:
                cv2.fillConvexPoly(m, p, 1)
        bare = cv2.dilate(m, np.ones((61, 61), np.uint8)) == 0
        if eye is self.eye:
            from sight import cell
            w, h = eye.size
            j, i = np.mgrid[2:h:4, 2:w:4]
            x, y = eye.place(np.c_[i.ravel(), j.ravel()]).T.reshape(2, *i.shape)
            bare &= cv2.resize(np.uint8(self.names.bare[cell(x, y)] & (np.hypot(x, y) < eyes.REACH) & (x > 0)), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return bare & ~self.hidden(eye)

    def steady(self):
        """If somebody has moved the camera above the desk, the wood's grain says how, and that is put right."""
        if self.plain.strange(self.last, self.alone(self.eye)) and (found := grain.moved(self.eye, self.plain.known(), self.last)) and found[1] > 3:
            self.plain.follow(self.eye, found[0])
            self.eye = found[0]
            self.save_eye()
            self.say(f"somebody has moved the camera above the desk: it was {found[1]:.0f} mm off. That is put right now")
            self.names.look(self.last, self.eye)

    def scenery(self):
        """The arm is out of the way and the list is right, so what the two cameras beside it see now counts for their empty scenes."""
        if self.plain and time.monotonic() - self.updated > 20:
            self.updated = time.monotonic()
            jobs = [(scene, ims, self.alone(eye)) for (eye, scene, _), ims in zip(self.scenes(), self.pictures())]
            threading.Thread(target=lambda: [scene.keep(np.mean(ims, 0), bare) for scene, ims, bare in jobs], daemon=True).start()

    def around(self, im, x, y):
        """What a picture by the camera above the desk shows around there, and where that is."""
        a, b = [np.clip(self.eye.pixel([x, y, 0]) + off, 0, self.eye.size).astype(int) for off in (-110, 110)]
        return im[a[1]:b[1], a[0]:b[0]].copy(), (x, y)

    def same(self, was, im):
        """Whether it still shows the same there. was: what around() has said."""
        now, before = self.around(im, *was[1])[0], was[0]
        return now.shape == before.shape and (cv2.absdiff(cv2.blur(now, (11, 11)), cv2.blur(before, (11, 11))).max(2) > 20).mean() < .01  # one picture alone is noisy

    def settle(self, n, reach=60, told=False):
        """Where number n, something open like a cup, is now, and whether it stands or has fallen over. Returns False if it isn't there, and None if that can't be told. Clear plastic hardly shows in a picture, but well in
        what that shows beyond the empty scene."""
        if not self.plain or self.plain.im is None:
            return None
        t, im = self.desk.things[n], self.scenes()[0][2]()
        if not self.names.size(t["name"]):  # it goes by its shape, and that is only a guess
            return None
        how = lambda: "down" if t.get("hollow") else bool(t.get("tipped")) and t["turn"]  # what stands is round
        (seen, at), (was, within, sure) = self.around(im, t["x"], t["y"]), self.settled.get(n, (None, 0, False))
        if was and was[2] == how() and self.same(was, im) and np.hypot(t["x"] - was[1][0], t["y"] - was[1][1]) < 8 and (sure or reach <= within):
            return sure  # nothing has changed there since the last time
        views = [(plain.View(eye, (t["x"], t["y"]), reach), scene, ims) for (eye, scene, _), ims in zip(self.scenes(), self.pictures()) if scene.im is not None and not scene.odd]
        views = [v.show(scene.beyond(ims[-1], v.part, np.mean([im[v.part] for im in ims], 0)), self.hidden(v.eye, n)) for v, scene, ims in views if v.shows]
        if not views:
            return None
        if not self.desk.settle(n, views, reach, told):
            self.settled[n] = (seen, at, how()), reach, False
            return False
        self.settled[n], t["well"] = ((*self.around(im, t["x"], t["y"]), how()), reach, True), self.hands.clock.perf_counter()
        t.pop("by_word", None)
        return True

    def ring(self, x, y, wide=91, high=77):
        """Where the open thing of that size stands by the lines of its rim, if that is within 60 mm of (x, y). None: it can't tell. By the wrist's camera if it sees all of it."""
        if self.sits and (at := self.rim(self.carried(), x, y, wide, high)):
            return at
        hides = cv2.dilate(self.shape.shape(self.eye, [self.hands.at()], self.hands.held), np.ones((5, 5), np.uint8))
        w = np.linspace(0, 2 * np.pi, 60)
        for r, z in ((wide / 2, high), (FOOT * wide, 1)):
            p = self.eye.pixel(np.c_[x + r * np.cos(w), y + r * np.sin(w), np.full(60, self.hands.high(x, y) + z)]) * hides.shape[1] / self.eye.size[0]
            if (cv2.remap(hides, np.float32([p]), None, cv2.INTER_NEAREST) > 0).mean() > .35:  # with the arm in front of it, it took other lines for them half the time
                return None
        im, looks = self.camera(), []
        for *was, size, at in self.ringed:
            if size == (wide, high) and np.hypot(x - was[1][0], y - was[1][1]) < 8 and self.same(was, im):
                return at
        for im in (im, self.camera()):
            slopes = eyes.faint(im)
            here, near = [eyes.ring(slopes, self.eye, (x, y), wide, 2 * FOOT * wide, high, reach) for reach in (8, 60)]
            looks.append(here if here[0] > .92 * near[0] else near)  # with things in it, other lines can fit about as well as its own
        (sure, at), (again, there) = looks
        at = tuple(((at + there) / 2).round(1).tolist()) if min(sure, again) > .8 and np.hypot(*(at - there)) < 6 else None
        if at:
            self.ringed.append((*self.around(im, *at), (wide, high), at))
        return at

    def rim(self, eye, x, y, wide, high, im=None):
        """The same in one picture by the wrist's camera, from near and nearly from above. It hangs some mm lower than the servos say, so that is tried too."""
        w = np.linspace(0, 2 * np.pi, 24)
        p = eye.pixel(np.c_[x + wide / 2 * np.cos(w), y + wide / 2 * np.sin(w), np.full(24, self.hands.high(x, y) + high)])
        if not ((p > 0) & (p < eye.size)).all():
            return None
        im = self.still() if im is None else im
        lower = lambda mm: eyes.Eye([*eye.camera[:3], *(eye.at - [0, 0, mm]), eye.camera[6]], eye.desk, eye.size, eye.bent)
        slopes = eyes.faint(im)
        there = lambda mm, near, reach: eyes.ring(slopes, lower(mm), near, wide, 0, high, reach)
        first = there(3, (x, y), 45)
        sure, at = max(first, *(there(mm, first[1], 6) for mm in (0, 6, 9)), key=lambda got: got[0])
        if sure < .9:  # at that height the lines of something else may fit better than its own
            sure, at = max((sure, at), *(there(mm, (x, y), 45) for mm in (0, 6, 9)), key=lambda got: got[0])
        return tuple(at.round(1).tolist()) if sure > .8 else None

    def reach(self, x, y, z, tilt=0, roll=-90):
        self.aim(f"go to {z / 10:.0f} cm over the desk" + ", with the gripper level" * (tilt > 60), self.pixel(x, y, z))
        wide, self.hands.told = max(0, self.hands.width()), tilt
        q = self.hands.pose((x, y), z, self.hands.tilted((x, y), tilt, roll, wide), roll, wide)
        self.ahead += self.hands.path(self.ahead[-1] if self.ahead else self.hands.here(), q)
        if z < OVER - 20:  # down there it has to be just so. Higher up it needn't stop, if the program goes on from there
            self.arrive()
        return round(90 - self.hands.kin.pitch(q))

    def arrive(self):
        """Goes where reach() has sent it since it last stood still, without a stop on the way."""
        rows, self.ahead = self.ahead, []
        if rows:
            self.hands.run(self.hands.reach(rows))

    def once_there(self, f):
        """f, but only once the arm is where reach() has sent it."""
        @functools.wraps(f)
        def run(*args, **kwargs):
            self.arrive()
            return f(*args, **kwargs)
        return run

    def sink(self, z=0, tilt=None):
        self.aim("go down", self.pixel(*self.hands.tip()[:2]))
        z = self.hands.run(self.hands.sink(z, tilt))
        self.say(f"sink: {z:.0f} mm over the desk")
        return round(z)

    def knows(self):
        """Whether what the open jaws have between them is "hard" or "soft", by what they have held before. None if nobody knows."""
        n, edge = self.desk.between(*self.gripped(self.hands.taken), self.apart or 0)
        t = self.desk.things.get(n, {})
        met = self.names.met.get(t.get("name"), {}) if self.names else {}
        if edge:
            return "hard"  # a wall between two fingertips doesn't bend
        return "soft" if t.get("soft") or met.get("soft") else "hard" if sum(grip[-1] for grip in met.get("grips", [])) >= 3 else None

    def jaws(self, mm, gently=False, thin=False):
        self.begin("open the jaws" if mm else "close the jaws")
        if mm:
            there = None
            if self.hands.holding():  # any less wouldn't let go of it
                mm, there = max(mm, min(self.hands.width() + 6, WIDEST)), self.gripped()
            self.hands.run(self.hands.jaw(mm))
            self.hands.held, self.apart = None, mm
            self.let_go_of(there)
            return mm
        self.hands.held or self.cool(grip=True)
        n = self.hands.held is None and self.desk.between(*self.gripped(), self.apart or 0)[0]
        self.hands.run(self.hands.clamp(gently, thin))
        if self.hands.gave:
            self.say("jaws: it gives way, so they hold it with little force and squeeze no further")
            if n in self.desk.things:
                self.desk.things[n]["soft"] = True
                if (name := self.desk.things[n]["name"]) and self.names:
                    self.about(name, self.names.met.get(name, {}).get("note", ""), soft=True)
        wall = self.desk.pinches(*self.gripped(self.hands.taken), self.apart or 0)
        self.hands.thin = self.hands.thin or wall is not None
        held = self.hands.holding()
        self.apart = held.wide if held else 0
        if not held:
            self.say("jaws: there is nothing between them")
            return 0
        if wall is not None:
            self.say(f"jaws: the wall of the {self.desk.things[wall]['name']} should be between them. They can't feel anything that thin")
            return 0
        if self.hands.thin:
            self.say(f"jaws: they read {held.wide:.1f} mm. They can't feel whether they have hold of anything that thin")
            return 0
        self.closed_on()
        x, y, z = self.hands.grasp(arm.read_arm(self.bus))[0]
        what, so_far = "something", ""
        if name := self.names.by_hand(x, y, held.turn, held.wide, z - self.hands.high(x, y)):
            self.learn(True)
            grips = [grip[-1] for grip in self.names.met[name]["grips"]]
            what, so_far = f"the {name} where it is", f". It has held {sum(grips)} of {len(grips)} times so far"
        self.say(f"jaws: holding {what} about {held.wide:.0f} mm wide{so_far}")
        return round(held.wide)

    def closed_on(self):
        """What lay between the jaws goes where the hand goes from now on."""
        self.desk.takes(*self.gripped(self.hands.taken), self.hands.held.wide)
        if taken := [t["name"] for t in self.desk.things.values() if t.get("inhand") and t["name"]]:
            self.expects(f"The hand has the {' and the '.join(taken)} between its two fingertips.")

    def let_go_of(self, there):
        """What they held is where the hand was then, see gripped(), and so one can say what should be so now."""
        for t in self.desk.leaves(*there) if there else ():
            cup = next((c for c in self.desk.things.values() if c is not t and c.get("open") and np.hypot(c["x"] - t["x"], c["y"] - t["y"]) < c["wide"] / 2), None)
            if not cup and not t.get("stands") and not t.get("open"):
                continue
            self.expects(f"The {t['name'] or 'thing'} that the hand has just let go of " + (f"is inside the {cup['name']}, not beside it." if cup else "stands by itself, upright, at the red ring."), (t["x"], t["y"]), there[0].tolist())

    def expects(self, claim, at=None, hand=None, waits=False):
        """Has brain.py's quick eyes look whether that is so in a moment, while the arm goes on. If it isn't, the brain hears of it at once. hand: where that is, if it has to leave first."""
        self.claims.append(dict(n=(self.claims[-1]["n"] if self.claims else 0) + 1, when=time.time(), claim=claim, at=at, hand=hand, waits=waits))

    def sees(self, claim, at=None):
        """Whether that is so in the pictures from now, by the same eyes. The arm waits for the answer. None if nobody can say."""
        self.arrive()
        self.expects(claim, at, waits=True)
        until = time.monotonic() + 6
        while (n := self.claims[-1]["n"]) not in self.answers and time.monotonic() < until and time.time() - self.glanced < 3:
            self.wait(.05)
        ok, words = self.answers.get(n, (None, "nobody has answered"))
        self.say(f"sees: {words}")
        return ok

    def sights(self, at=None):
        """The newest picture of each camera as it is, for those eyes, and the fingertips from near. at: a place on the desk, with a red ring around it."""
        when = self.taken()
        self.seer.offsets = self.hands.kin.offsets
        tip = self.seer.fk(min([*self.past], key=lambda p: abs(p[0] - when))[1])[0].copy()
        wrist = eyes.carried(self.sits, tip, self.seer.d.xmat[self.seer.gripper].reshape(3, 3).copy(), self.eye.desk)
        out = {}
        for what, im, eye in zip(("above", "wrist", "side"), self.shots(), (self.eye, wrist, self.side_eye)):
            if im is None:
                continue
            if what == "wrist":
                im = self.under(im, eye, tip)
            if what == "side" and eye:
                out["close"] = eyes.close_up(im, eye, tip)
            if at and eye and (np.r_[at, 0] - eye.at) @ eye.R[:, 2] > 30:
                im, a = im.copy(), np.linspace(0, 2 * np.pi, 24)
                cv2.polylines(im, [np.int32(np.clip(eye.pixel(np.c_[at[0] + 24 * np.cos(a), at[1] + 24 * np.sin(a), 0 * a + self.hands.high(*at)]), -4000, 4000))], True, (0, 0, 255), 2)
            out[what] = cv2.resize(im, (768, 432), interpolation=cv2.INTER_AREA)
        return [json.dumps([k for k, im in out.items() if im is not None]), *[jpeg(im, 80) for im in out.values() if im is not None]]

    def gripped(self, q=None):
        """Where the middle between the closed jaws is (mm), how the gripper is turned, and how high the desk is there. q: at those joint angles, like hands.taken."""
        p, turn = self.hands.grasp(arm.read_arm(self.bus) if q is None else q)
        return p, turn.as_matrix(), self.hands.high(*p[:2])

    def feel(self, x, y, z, tilt=0, roll=-90):
        self.aim("feel its way there", self.pixel(x, y, z))
        self.hands.told = tilt
        left = self.hands.run(self.hands.feel(self.hands.pose((x, y), z, tilt, roll, max(0, self.hands.width()))))
        self.say(f"feel: something stopped it {left:.0f} mm before that" if left else "feel: nothing was in its way")
        return round(left)

    def stroke(self, points, tilt=0, roll=-90, speed=40):
        points, self.hands.told = np.array(points, float), tilt
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        points = np.array([np.interp(np.unique(np.r_[far, np.arange(0, far[-1], 10)]), far, v) for v in points.T]).T  # a cm apart at most, or it wouldn't go straight
        self.aim("go through there", *[self.pixel(*p) for p in points[::3]])
        self.hands.run(self.hands.stroke(np.array([self.hands.pose((x, y), z, tilt, roll, max(0, self.hands.width())) for x, y, z in points]), far[-1] / speed))
        self.say(f"stroke: {far[-1]:.0f} mm")

    def twist(self, deg):
        self.aim("turn it on the spot", self.pixel(*self.hands.tip()))
        went = self.hands.run(self.hands.twist(deg))
        self.say(f"twist: turned by {went:.0f} deg" + ", and then it was stuck" * bool(abs(went) < abs(deg) - 5))
        return round(went)

    def give(self, name):
        self.take(name)
        thin = self.names.took.thing.way()[0] - self.hands.held.turn  # its thin end points back to the arm then, like the blades of scissors
        (x, y, z, tilt), wide = GIVE, self.hands.held.wide
        there = self.hands.pose((x, y), z, tilt, np.clip(turned(180 - thin), self.hands.kin.lo[4] + 1, self.hands.kin.hi[4] - 1), wide)
        self.aim("hold it out", self.pixel(x, y, z))
        try:
            self.hands.run(alongside(self.hands.reach(self.hands.path(self.hands.here(), there)), self.mind(None, None, -np.inf)))
        except Upset:  # their hand is there already: then right where it is
            pass
        if not self.hands.holding():
            raise Refused(f"it lost the {name} on the way there")
        self.say(f"give: somebody can pull at the {name} now")
        if not self.hands.run(self.hands.tug(60)):
            self.put("at", self.room(100))
            return self.say(f"give: nobody took the {name}, so it lies on the desk again")
        self.jaws(wide + 15)
        self.say(f"give: somebody pulled at the {name}, and it let go")
        self.fresh(fold=False)  # until their hand is gone: they may still have it between the jaws

    def still(self):
        """The wrist camera's picture once the arm has stopped swinging, for up to 3 s after a move. Until then it is blurred."""
        if self.stood[0] == self.hands.runs and time.monotonic() - self.stood[1] < 3:  # it hasn't moved since: what looks at the same picture needn't read it again
            return self.stood[2]
        a, b = self.wrist(), self.wrist()
        for _ in range(15):
            self.wait(.02)
            a, b, c = b, self.wrist(), a
            if max(eyes.shift(c, a), eyes.shift(a, b)) < 1:  # twice, because it also stands still where it turns round
                break
        if self.sits and not self.sim and 80 < self.hands.tip()[2] < 200:
            self.views = [*self.views[-15:], (b.copy(), self.carried(), abs(self.hands.at()[4] + 90) > 25)]
            threading.Thread(target=self.turned, args=(self.eye, self.views[-1]), daemon=True).start()
        self.stood = self.hands.runs, time.monotonic(), b
        return b

    def snap(self, wrist=False):
        im = self.still() if wrist else self.camera()
        self.close = self.carried() if wrist and self.sits else self.close
        self.snaps.append(jpeg(im, 70))
        return im.copy()

    def push(self, a, b):
        self.aim("push", a, b)
        self.hands.run(self.hands.push(self.mm(a), self.mm(b)))
        self.say("push: done")

    def grab(self, a, b, high, on=0):
        return self.pick(a, b, high, max(on, 3), lift=False)  # clear of the desk: it will be pulled along

    def drop(self):
        if self.args.ask:
            self.click("Let it let go")
        self.hands.run(self.hands.drop())

    def way(self, toward):
        """The direction from what it holds to that pixel (deg from x)."""
        if not self.hands.holding():
            raise Refused("it isn't holding anything: pick or grab what the move is for")
        x, y = self.mm(toward) - self.hands.grasp(arm.read_arm(self.bus))[0][:2]
        return np.degrees(np.arctan2(y, x))

    def watch(self, name, toward, note):
        if not self.page:
            raise Refused("nobody can show it anything without the page")
        self.say(f"watch: {'drag the gripper by its arrows' if self.sim else 'take the gripper in your hand'}, lead it through {name}, and press Done")
        way = self.way(toward)
        if self.sim:
            self.page.mouse(self.bus)
        try:
            move = self.hands.run(self.hands.led(way, self.page.button("Done")))
            self.say("watch: let go of it now")
            self.hands.run(self.hands.wait(2))
        finally:
            self.page.offer = None
            if self.sim:
                self.page.hand.remove()
                self.bus.hand = None
        self.moves.mkdir(exist_ok=True)
        (self.moves / f"{name}.json").write_text(json.dumps({"note": note, "move": np.round(move, 3).tolist()}))
        self.say(f"watch: kept as {name}. It ends {np.linalg.norm(move[-1][:3]):.0f} mm from where it began, turned by {np.degrees(np.linalg.norm(move[-1][3:])):.0f} deg")

    def again(self, name, toward):
        file = self.moves / f"{name}.json"
        if not file.exists():
            raise Refused(f"nobody has shown it {name}. It knows {', '.join(f.stem for f in self.moves.glob('*.json')) or 'no moves yet'}")
        rows, points = self.hands.like(json.loads(file.read_text())["move"], self.way(toward))
        self.aim(f"do {name}", *[self.eye.pixel(p) for p in points])
        try:
            self.hands.run(self.hands.go(rows, speed=SPEED / 2))
            self.say(f"again: did {name}")
        except Bumped:
            at = self.hands.grasp(arm.read_arm(self.bus))[0]
            self.say(f"again: {name} met something and stopped pushing there, {np.linalg.norm(at - points[-1]):.0f} mm from its end")

    def wait(self, seconds):
        self.hands.run(self.hands.wait(seconds))

    def write(self, text, moved=False):
        t = self.typist
        if self.hands.holding():
            raise Refused("it is holding something: put that down first")
        if odd := set(text) - {*PLAIN, *SHIFTED, "\t", "\n"}:
            raise Refused(f"write: it can't type {' '.join(map(repr, sorted(odd)))}, so it hasn't typed anything")
        self.begin("type")
        asked = len(self.said)
        t.text, t.there = text, ""  # for the live page
        if t.map is None or moved:
            self.say("write: show it where the keys are. It comes forward and goes soft. Take it by the gripper, and with its tip press 1, -, Z, / and the space "
                     "bar, each in the middle")
            if self.args.ask:
                self.click("Let it come forward")
            self.hands.run(t.reach())
            if self.sim:
                self.bus.shows(SHOW)
            self.hands.run(t.learn(self.say))
        if not t.at:
            t.plan()  # takes seconds: not once somebody has said go and waits for it
        if self.sim:
            self.bus.shift = 0  # the right arrow key would do that
        else:
            sticky = "press Shift five times and say yes to Sticky Keys. Then " * bool(t.shiftless(text))
            self.say(f"write: {sticky}click where this should go, press the right arrow key there, and stay in that window and that tab until it's done:"
                     f"\n```\n{text}\n```")
            self.hands.run(t.ready(text, self.say))
        del self.said[asked:]  # the person has done all that
        self.say("write: typing now")
        t.there, self.hands.pace = "", 1
        try:
            self.hands.run(t.type(text, self.cool))
        finally:
            self.hands.pace = self.args.pace
            good = len(commonprefix([t.there, text]))
            self.say(f"write: {good} of {len(text)} characters are there" + f", and then {t.there[good:]!r}" * (good < len(t.there)))

    def policy(self, ask):
        self.aim(ask)
        if self.small.fingers:
            if not self.fingers:
                raise Refused("the wrist's camera isn't calibrated yet: calibrate() first")
            self.small.calibrate(self.eye, self.fingers)
        try:
            return self.hands.run(alongside(self.small.do(ask, self.say), self.mind(None, None, -np.inf)))
        except Upset as why:
            raise Refused(f"policy: it stopped, because {why}")

    def learnt(self, skill, thing):
        """Whether there is a small model like vla/touch.py's that has learnt that with things of that size, and as far out as the hand is now."""
        if getattr(self.side, "at", np.inf) < time.monotonic() - 2:  # it looks through that camera, which has stopped
            return False
        sizes, out = getattr(self.small, "sizes", {}), getattr(self.small, "out", {}).get(skill.split()[0], (1, 0))
        return out[0] <= np.hypot(*self.hands.tip()[:2]) <= out[1] and all(a <= thing[side] <= b for side, (a, b) in sizes.items())

    def by_eye(self, skill, thing):
        """The last seconds of a grip or of a set-down by that model, which looks five times a second as it goes: "grip", "grip by the end" or "stand". Returns how wide it is what it holds
        then. None: that is for the program, which goes on from where it was, because the model hasn't learnt that, or has only hesitated."""
        if not self.learnt(skill, thing):
            return None
        if skill != "stand":
            self.cool(grip=True)
        self.begin("set it down by reflex" if skill == "stand" else "grip it by reflex")
        there, began = self.gripped() if self.hands.holding() else None, self.hands.here()
        while bool(self.hands.holding()) == (skill == "stand"):
            try:
                self.hands.run(alongside(self.small.do(skill, self.say, [thing[side] for side in self.small.sizes]), self.mind(None, None, -np.inf)))
                break
            except Upset as why:  # it goes on from there
                self.upset(why)
            except Refused as why:  # an idea that would have led nowhere: that is a miss
                self.say(f"{why}. That counts as a miss")
                break
        if self.hands.holding():
            there or self.closed_on()
            return round(self.hands.width())
        if skill != "stand" and not self.hands.grip.closed:  # it has learnt on blocks that lie free, and doesn't know when to close where others touch them
            self.ahead += self.hands.path(self.hands.here(), began)
            self.arrive()
            return None
        self.let_go_of(there)
        return 0

    def miss(self, a, b, to=None):
        self.aim("miss", a, b)
        self.hands.run(self.hands.miss(self.mm(a), self.mm(b), None if to is None else self.mm(to)))

    def demo(self, ask, name=None, fresh=True):
        from demo import Demo
        kept = HERE.parent / "vla" / "recordings" / ("sim" if self.sim else "")  # the real arm's model shouldn't learn from a simulated one
        return Demo(self.hands, self.now, ask, kept, name, fresh)

    def see(self):
        self.hands.run(self.hands.park())
        self.last = self.camera()
        return self.last.copy()


def serve(robot, pool):
    """The robot's tools, for an agent."""
    typing = (TYPING + ". In this simulation somebody does all that for you" * robot.sim) * bool(robot.typist)
    mcp = MCPServer("arm", instructions=ABOUT % (-robot.hands.kin.lo[0], robot.hands.kin.hi[0]) + HAND * bool(robot.names) + DEMO * bool(robot.wrist) + typing)  # Claude Code cuts this off after 4096 characters, and each description too

    async def on_arm(f, *args):
        """f(*args) on the robot's thread. If the agent's call is cancelled, with Esc in Claude Code, the arm stops."""
        try:
            return await asyncio.wrap_future(pool.submit(f, *args))
        except asyncio.CancelledError:
            robot.hands.stopped = True  # and no Go on: whoever pressed Esc has to tell the agent what next
            raise
        except OSError as e:  # the camera has gone. MCP by itself would only say that there was an error
            return str(e)

    @mcp.tool()
    async def look():
        """A picture of the desk now. Nothing moves."""
        return await on_arm(robot.look)

    @mcp.tool(description=RUN + (POLICY + robot.small.knows if robot.small else ""))
    async def run(program: str):
        return await on_arm(robot.run_fresh, program)

    if robot.names:
        @mcp.tool(description=NAMES)
        async def run_by_name(program: str):
            return await on_arm(robot.run_fresh, program, True)

        @mcp.tool()
        async def act(program: str, known: dict[str, str] = {}):
            """For brain.py: one short move of many, see moves(). The arm stays where that ends, with what it holds. known: {name: source} of what else it may call, from then on."""
            robot.defined |= known
            return await on_arm(robot.act, program)

        @mcp.tool()
        async def glance():
            """For brain.py, at any time, also while a program runs: what the arm believes and does, and the newest pictures with that drawn on them."""
            return robot.glance()

        @mcp.tool()
        async def news(known: list = []):
            """For brain.py: what somebody has said, whether they have stopped the arm, and what its moves ask. It answers as soon as that is no longer what is `known`, or after a second."""
            for _ in range(50):
                now = [len(robot.orders), robot.halted, robot.claims[-1]["n"] if robot.claims else 0]
                if now != known:
                    break
                await asyncio.sleep(.02)
            robot.glanced = time.time()
            return json.dumps(dict(known=now, orders=robot.orders, stopped=robot.halted, claims=[*robot.claims]))

        @mcp.tool()
        async def belief():
            """For brain.py, at any time: all that the arm takes for true, for twin.py to make a copy of the desk."""
            return robot.belief()

        @mcp.tool()
        async def pushed(things: dict[int, dict]):
            """For brain.py: where its copy of the desk has what the last program has pushed away. The next look knows better."""
            for n, t in things.items():
                if n in robot.desk.things:
                    robot.desk.things[n] |= t | dict(whole=False)

        @mcp.tool()
        async def mend(program: str):
            """For brain.py: a program that only puts the list right, or reads something. At once, also while the arm is at something else."""
            return robot.mend(program)

        @mcp.tool()
        async def sights(at: list[float] | None = None):
            """For brain.py's quick eyes, at any time: what they are, and the newest pictures as they are."""
            return robot.sights(at)

        @mcp.tool()
        async def answer(n: int, ok: bool | None, words: str):
            """For brain.py's quick eyes: whether claim number n is so."""
            robot.answers[n] = ok, words

        @mcp.tool()
        async def replay():
            """For brain.py: pictures of how the last act() went, in the order of time."""
            return await asyncio.to_thread(robot.replay)

        @mcp.tool()
        async def learnt(write: list[str], strike: list[int]):
            """For brain.py: adds lines to its notebook, and strikes those with these numbers."""
            return robot.notebook(write, strike)

        @mcp.tool(name="practised")
        async def grown(code: str, worked: int, desks: int):
            """For brain.py: keeps a move that it has written and tried on imagined desks. Returns how it is offered from now on."""
            file = robot.moves / f"{ast.parse(code).body[-1].name}.py"
            store(file, code)
            robot.defined.pop(file.stem, None)  # a program's own of that name would hide it
            counts = file.parent.with_name("practised.json")
            save(counts, (json.loads(counts.read_text("utf-8")) if counts.exists() else {}) | {file.stem: dict(worked=worked, desks=desks, date=time.strftime("%Y-%m-%d"), source=zlib.crc32(file.read_text("utf-8").encode()))})
            return learn.moves(robot.moves, practised, file.stem)

        @mcp.tool()
        async def moves(own: bool = False):
            """For brain.py: the short moves that act() has. own: only those that it has worked out itself, as code."""
            if own:
                return "\n".join(f.read_text("utf-8") for f in sorted(robot.moves.glob("*.py")) if learn.moves(robot.moves, which=f.stem))
            anew = lambda f: ast.parse(file.read_text("utf-8")).body[-1] if (file := robot.moves / f"{f.name}.py").exists() else f
            built_in = "\n".join(f"{f.name}({ast.unparse(f.args)}): {ast.get_docstring(f)}" for f in ast.parse((HERE / "acts.py").read_text("utf-8")).body
                                 if isinstance(f, ast.FunctionDef) and ast.get_docstring(f) for f in [anew(f)])
            return built_in + (f"\nAnd these you have worked out yourself on other days, and practised in your imagination. why, also and fails are what you have found out then, so that you can use one for something it wasn't made for, or a piece of it:\n{own}" if (own := learn.moves(robot.moves, practised)) else "")

        @mcp.tool()
        async def sources():
            """For learn.py: the code of all moves by name, as it is now."""
            return json.dumps(definitions((HERE / "acts.py").read_text("utf-8")) | {f.stem: f.read_text("utf-8") for f in robot.moves.glob("*.py")})

        @mcp.tool()
        async def order(words: str, at: float = 0):
            """For the quick half, before it does anything: what the person has said. All programs from then on are for that, so back() can undo them together."""
            return robot.told(words, at)

        @mcp.tool()
        async def moved(name: str | None = None):
            """For the quick half: what moved() says in a program, but while another one runs. LATER if it would have to look for that first."""
            return robot.memory.tells(robot.names, name) if not name or name in robot.memory.known.values() else "LATER"

    @mcp.tool()
    async def stop():
        """Stops the arm at once, like its Stop button: for a person who says so while it moves."""
        robot.stop()
        return STOPPED

    @mcp.tool()
    async def enough(watching: bool = False):
        """Ends the program that runs, as soon as the arm is up: for when somebody wants something else now. It goes on holding what it has. watching: not before
        it only watches the desk."""
        if watching:
            robot.wanted = True
        else:
            robot.hands.enough = True
        return "The program that runs ends as soon as the arm is up."

    if not robot.sim and not robot.blind:
        @mcp.tool()
        async def wait_for_change(seconds: float = 120):
            """Watches the desk, without moving, until something on it has changed and it is quiet again. For when the person wants you to wait for
            something, like `when I put the pen down, ...`. You get the new picture then, or after that many seconds."""
            return await on_arm(robot.wait_for_change, seconds)

    @mcp.tool(description=CALIBRATE + WRIST * bool(robot.small and robot.small.fingers))
    async def calibrate():
        return await on_arm(robot.calibrate)

    @mcp.tool()
    async def calibrated(tips: list[tuple[float, float] | None], fingers: list[tuple[float, float]] | None = None):
        """tips: the pixel (x, y) of that finger's tip in each of calibrate()'s pictures, in order. null where you can't see it.
        fingers: only if it also gave you pictures from the wrist."""
        return await on_arm(robot.calibrated, tips, fingers)

    web = uvicorn.Server(uvicorn.Config(mcp.streamable_http_app(), host="127.0.0.1", port=robot.args.port, log_level="warning", timeout_graceful_shutdown=1,
                                        timeout_keep_alive=3600))  # s. After 5 it would hang up on Opus just as that has thought of something
    leave = web.handle_exit
    web.handle_exit = lambda *a: (robot.stop(), leave(*a))  # Ctrl+C: the arm first
    web.run()


def stop_keys(stop):
    """Any of keys.py's keys stops the arm here too, whatever window you are in."""
    import keys
    if not all([keys.user32.RegisterHotKey(None, k, keys.MOD_NOREPEAT, k) for k in (keys.F1, keys.F2, keys.F3, keys.F4, keys.F6)]):  # every one of them
        print("Some of the keys F1, F2, F3, F4 and F6 don't stop the arm: another program has them. The page's button does.")
    while True:
        if keys.pressed():
            stop()
        time.sleep(.02)


def webcam(which):
    """Its number for OpenCV, from that or from a part of its name in Windows. The numbers change when you plug another one in."""
    if which.isdigit():
        return int(which)
    from live import names
    found = [i for i, name in enumerate(names()) if which in name]
    if len(found) != 1:
        raise argparse.ArgumentTypeError(f"{len(found)} webcams have {which!r} in their name. There are: {', '.join(names())}")
    return found[0]


def live_page(sim):
    """Starts live.py, unless one is there already. Returns it, to end it again. It leaves the webcams alone in simulation."""
    try:
        socket.create_connection(("127.0.0.1", PAGE), 1).close()
    except OSError:
        return subprocess.Popen([sys.executable, str(Path(__file__).with_name("live.py")), *["--high=", "--low="] * sim], stdout=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)  # so that Ctrl+C here is for the arm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--real", action="store_true", help="the real arm. Without this it is a simulated one")
    ap.add_argument("--camera", type=webcam, help="which webcam looks at the desk: a part of its name in Windows, or its number. Without one the real arm can only type")
    ap.add_argument("--serial", help="the servo board's serial port (default: the only one plugged in)")
    ap.add_argument("--id", default="makecu", help="lerobot-calibrate's --robot.id for this arm (default makecu)")
    ap.add_argument("--alone", action="store_true", help="go on without asking after it has run into something, up to three times in a row, and after a stop as soon as somebody says what they want")
    ap.add_argument("--ask", action=argparse.BooleanOptionalAction, help="wait for a click on the page before each move. The real arm does, unless --no-ask")
    ap.add_argument("--task", choices=TASKS, default="tidy", help="which of tasks.py's desks the simulated arm is at")
    ap.add_argument("--seed", type=int, default=0, help="another number puts the things elsewhere")
    ap.add_argument("--view", choices=("stand", "laptop"), default="stand", help="where the simulated camera is")
    ap.add_argument("--fast", action="store_true", help="simulate as fast as it goes, without the page")
    ap.add_argument("--policy", type=Path, help="a model for the agent to hand jobs to: a file that pi/train.py made, or a folder that vla/small.py, vla/train.py or vla/touch.py made. On the real arm it also needs --wrist")
    ap.add_argument("--wrist", type=webcam, help="which webcam is on the real arm's wrist, for --policy and demo()")
    ap.add_argument("--side", type=webcam, help="a webcam that sees the desk from the side, for brain.py. The arm itself doesn't go by it")
    ap.add_argument("--pace", type=float, default=1, choices=(1, 1.5, 2), help="how fast the arm moves: 2 is twice as fast. Try 1.5 first. It types at 1 all the same")
    ap.add_argument("--left", type=float, metavar="DEG", help="how far its base may turn to its left. 42 keeps it away from somebody who sits there")
    ap.add_argument("--names", action="store_true", help="let it find things by name. It needs vla/'s environment, and 3 GB on an Nvidia card")
    ap.add_argument("--watch", action=argparse.BooleanOptionalAction, default=True, help="look at every picture of the desk while it takes and puts things, and stop for a hand. --no-watch if it stops for hands that aren't there")
    ap.add_argument("--program", type=Path, help="run this program and stop: no agent needed")
    ap.add_argument("--eye", help="the camera's calibration")
    ap.add_argument("--log", help="a folder for what happens (default: one for each run, in agent/logs)")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    if args.real and args.policy and None in (args.camera, args.wrist):
        ap.error("--policy looks through two cameras: say which with --camera and --wrist")
    if args.real and args.policy and (args.policy / "touch.pt").exists() and args.side is None:
        ap.error("that model looks through the camera at the side: say which with --side")
    if args.real and args.fast:
        ap.error("--fast is only for the simulated arm")
    args.ask = args.real if args.ask is None else args.ask
    args.eye = args.eye or (HERE.parent / "calibration" / "eye.json" if args.real else HERE / f"sim_eye_{args.view}.json")

    bus = None
    if args.real:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x8000)  # above normal, for a busy PC
        input("Clear the desk around the arm, put the arm in its rest pose, then press Enter. ")
        try:
            bus = arm.open_arm(args.serial, args.id)
        except (OSError, SystemExit) as e:
            raise SystemExit(f"Can't open the arm: {e}\nOnly one program can talk to it, so stop the others. If one of them was keys.py or this, "
                             "let that put the gripper's limits back:  uv run keys.py --release")
        if args.camera is not None:
            borrow(args.camera)
    pool = ThreadPoolExecutor(1)
    robot, page = pool.submit(Robot, args, bus).result(), None
    try:
        if args.real:
            threading.Thread(target=stop_keys, args=(robot.stop,), daemon=True).start()
        if robot.page:
            tell(robot, pool.submit(threading.get_ident).result())
            page = live_page(robot.sim)
            pool.submit(lambda: robot.show(arm.read_arm(robot.bus))).result()
        if args.program:
            if robot.page:
                print(f"The arm is on http://localhost:{PAGE}" + ", and waits there for you to let it move" * args.ask)
            job = pool.submit(robot.run, args.program.read_text("utf-8"))
            while not job.done():  # on Windows Ctrl+C doesn't get through to job.result()
                time.sleep(.2)
            return job.result()

        def idle():
            while True:
                time.sleep(1)
                pool.submit(robot.tick).result()
        threading.Thread(target=idle, daemon=True).start()
        if robot.page:
            print(f"The arm is on http://localhost:{PAGE}. In another terminal:  claude --mcp-config agent/mcp.json\n"
                  "If you had them open already, reload the page and start Claude again")
            if robot.sim:
                print(f"The desk is on {robot.page.view.url}. Something to ask it: {robot.ask}")
            print("Ctrl+C ends this." + " The arm goes on holding: let it go with  uv run keys.py --release  before you start this again." * args.real)
        serve(robot, pool)
    finally:
        robot.stop()
        if page:
            page.terminate()
        try:
            pool.submit(robot.leave).result(5)
        except TimeoutError:  # a program that sleeps or loops doesn't give the arm's thread back
            skills.gripper.Gripper(robot.bus).tick()
            os._exit(1)


if __name__ == "__main__":
    main()
