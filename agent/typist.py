"""Types on this computer's keyboard with the shut fingertips, one key at a time. Somebody has to show it once where the keyboard
is: they lead the fingertip onto five keys, and the computer says which ones went down. That gives the place of all the others.

The computer also says when a key goes down. So the arm knows what is there so far, and takes back what it got wrong.
"""
import ctypes
import json
from os.path import commonprefix

import numpy as np

from hands import Refused
from skills.compliant import compliant

SHIFT = "shift"
# A US keyboard: how far the middle of each key is across from the one left of 1, how far down from the numbers, and how wide it is.
# All in keys. \b is Backspace
KEYS = {key: (x + i, row, 1) for row, (x, keys) in enumerate(((0, "`1234567890-="), (1.5, "qwertyuiop[]"), (1.75, "asdfghjkl;'"), (2.25, "zxcvbnm,./")))
        for i, key in enumerate(keys)}
KEYS |= {"\b": (13.5, 0, 2), "\t": (.25, 1, 1.5), "\\": (13.75, 1, 1.5), "\n": (13.4, 2, 2.2), SHIFT: (.6, 3, 2.2), " ": (6.5, 4, 5.5)}
SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?ABCDEFGHIJKLMNOPQRSTUVWXYZ', "`1234567890-=[]\\;',./abcdefghijklmnopqrstuvwxyz"))  # and the key for each
PLAIN = {*SHIFTED.values(), " "}  # the keys that Backspace can take back
SHOW = "1-z/ "  # the keys to show it: the corners, and the space bar
ARROW = 0x27  # Windows' number for the right arrow key
UP, PRESS = 12, 10  # mm over a key on the way from one to the next, and how far below it the arm aims to push it down: about 4 N
FAST = 60  # deg/s
TRIES = 10  # presses for one character, before it gives up


def typed(text, shift, key):
    """What a computer makes of a key that goes down: its text after that, and whether Shift now waits for the next key."""
    if key == SHIFT:
        return text, True
    if key == "\b":
        return text[:-1], False
    c = {k: c for c, k in SHIFTED.items()}.get(key, key) if shift else key
    return text + (c if key in KEYS else ""), False


class Keyboard:
    """This computer's own, through Windows."""

    def __init__(self):
        self.ask, self.down = ctypes.windll.user32, set()
        self.names = {self.ask.VkKeyScanW(ord(key)) & 255: key for key in KEYS if key != SHIFT} | dict.fromkeys((0x10, 0xA0, 0xA1), SHIFT)

    def pressed(self):
        """Which keys have gone down since the last time this was asked. One that isn't in KEYS goes by Windows' number for it.
        `down` has the ones that still are."""
        now, was = {n: self.ask.GetAsyncKeyState(n) for n in range(8, 255)}, self.down
        self.down = {n for n, state in now.items() if state & 0x8000}
        return {self.names.get(n, n) for n in now if now[n] & 1 or n in self.down - was}  # another program can use up the 1, by asking too

    def window(self):
        """The one in front, that gets what is typed."""
        return self.ask.GetForegroundWindow()

    def sticky(self):
        """Is Windows' Sticky Keys on? Then a tap on Shift counts for the next key."""
        now = (ctypes.c_uint * 2)(8, 0)
        self.ask.SystemParametersInfoW(0x3A, 8, now, 0)
        return now[1] & 1


class Typist:
    def __init__(self, hands, keyboard, file, stop):
        """keyboard: a Keyboard, or the simulated one of table.py. file: where to keep what it has been shown. stop(): stops the arm."""
        self.hands, self.keyboard, self.file, self.stop = hands, keyboard, file, stop
        self.map, self.at, self.slip = None, None, np.zeros(2)
        if file.exists():
            self.map = np.array(json.loads(file.read_text()))  # mm = map @ [1, across, down]

    def place(self, key):
        """Where the fingertip is when that key goes down (mm)."""
        return self.map @ [1, *KEYS[key][:2]]

    def plan(self):
        """The arm at every key. That takes a few seconds, so press() only moves a little from there."""
        h, places = self.hands, [*map(self.place, KEYS)]
        tips = [(x, y, z - h.high(x, y)) for x, y, z in places]
        rows, _ = h.either(lambda _: tips, np.degrees(np.arctan2(self.map[1, 1], self.map[0, 1])))  # the fingertips' thin side across
        self.at = dict(zip(KEYS, zip(rows, places)))

    def beside(self, q, mm):
        """The arm with its tip a few mm from where q has it."""
        fk = lambda q: self.hands.kin.fk(q)[0]
        to = fk(q) + mm
        for _ in range(2):
            q = q + np.linalg.pinv(np.array([fk(q + d) - fk(q) for d in np.eye(5)]).T) @ (to - fk(q))
        return q

    def reach(self):
        """To where somebody can take hold of it."""
        yield from self.hands.jaw(0)
        yield from self.hands.go(self.hands.line([(200, 0, 100)], 90)[0])

    def learn(self, say):
        """Gives way to a person's hands until they have pressed every key of SHOW with the fingertip."""
        h, tips = self.hands, {}
        self.keyboard.pressed()  # what went down before this doesn't count
        for goals in compliant(h.bus, h.kin):
            yield goals
            for key in self.keyboard.pressed() & set(SHOW):
                if key not in tips:
                    say(f"write: got {'the space bar' if key == ' ' else key.upper()}")
                tips[key] = h.tip()
            if len(tips) == len(SHOW) and not self.keyboard.down:
                break
        say("write: that's all of them. Let go of it now")
        yield from h.wait(2)
        keys, tips = np.array([[1, *KEYS[key][:2]] for key in tips]), np.array([*tips.values()])
        self.map, self.at = np.linalg.lstsq(keys, tips, rcond=None)[0].T, None
        off = np.linalg.norm(keys @ self.map.T - tips, axis=1).max()
        yield from h.park()
        if off > 6:
            self.map = None
            raise Refused(f"write: those five don't lie like the keys of a US keyboard, one is {off:.0f} mm off. Try again, with the fingertip in the middle of each")
        self.keep()

    def keep(self):
        self.file.parent.mkdir(exist_ok=True)
        self.file.write_text(json.dumps(self.map.tolist()))

    def ready(self):
        """Waits until somebody has clicked where the text should go, and pressed the right arrow key there."""
        self.keyboard.pressed()
        while ARROW not in self.keyboard.pressed():
            yield {}
        yield from self.hands.wait(1)

    def type(self, text, check):
        """check() is called before each key, and can end it. `there` is what the computer has of the text, however this ends."""
        self.there, self.shift = "", False
        self.keyboard.pressed()
        if odd := set(text) - {*KEYS, *SHIFTED}:
            raise Refused(f"write: a US keyboard has no key for {' '.join(sorted(odd))}")
        self.shiftable(text)
        if not self.at:
            self.plan()
        yield from self.hands.jaw(0)
        window, best, tries = self.keyboard.window(), 0, 0
        while self.there != text:
            check()
            if self.keyboard.window() != window:
                raise Refused("write: another window came to the front")
            good = len(commonprefix([self.there, text]))
            c = text[good] if good == len(self.there) else "\b"
            if good > best:
                best, tries = good, 0
            if tries >= TRIES:
                self.file.unlink()
                self.map = None
                raise Refused(f"write: it can't find the key for {c!r} any more. The keyboard has moved: next time it will ask to be shown")
            self.shiftable(c)  # again, since Windows switches it off when Shift goes down together with another key
            went = yield from self.press(SHIFT if c in SHIFTED and not self.shift else SHIFTED.get(c, c))
            tries += 1 if went else 3  # it pushes harder every time that nothing goes down

    def shiftable(self, text):
        if set(text) & set(SHIFTED) and not self.keyboard.sticky():
            raise Refused("write: capitals and signs like ? ! @ : need Shift held down, and it has one finger. Somebody has to press Shift five times and say "
                          "yes to Sticky Keys: Windows then keeps Shift for the next key. Or leave those out")

    def heard(self, key):
        """The keys that have gone down since the last time. key: the one it is after."""
        new = sorted(self.keyboard.pressed(), key=lambda k: k == key)  # of two at once count the wrong one as the first: then both get taken back
        for k in new:
            self.there, self.shift = typed(self.there, self.shift, k)
        return new

    def press(self, key):
        """Down until the computer says that a key has gone down, and up. If that was another one, or none, it corrects its map.
        Returns what went down."""
        h, (q, was), went = self.hands, self.at[key], []
        off = self.place(key) - was - [*self.slip, 0]
        over, low = (self.beside(q, off + [0, 0, z]) for z in (UP, -PRESS))
        for skill in (h.go(over, speed=FAST, keep=True), h.wait(.05)):
            for goals in skill:
                yield goals
                if self.heard(key):  # not from the arm: it is over the keys
                    self.stop()
        try:
            for skill in (h.go(low, .25, keep=True), h.wait(.2)):
                for goals in skill:
                    yield goals
                    if went := self.heard(key):
                        break
                if went:
                    break
            self.slip += .2 * (h.tip() - self.place(key))[:2]  # pushing, the tip slides a little: so aim that much to the other side
            for goals in h.go(over, .15, keep=True):
                yield goals
                went += self.heard(key)  # one beside it can follow a little later
        finally:
            h.bus.sync_write("Goal_Position", h.goals(over))  # also on a stop, or the key would repeat
        if went == [key]:
            return went
        if set(went) - PLAIN - {SHIFT, "\b"}:
            raise Refused(f"write: it hit {' and '.join(map(repr, went))} for {key!r}, and Backspace can't take that back. See what it did")
        wrong = set(went) - {key}
        for other in wrong:  # away from it, by a quarter of a key
            self.map[:2, 0] += (self.place(key) - self.place(other))[:2] / 4 / len(wrong)
        if not went:  # it didn't get down there
            self.map[2, 0] -= 3
        self.keep()
        return went
