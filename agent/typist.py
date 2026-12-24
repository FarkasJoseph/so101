"""Types on this computer's keyboard with the shut fingertips, one key at a time. Somebody has to show it once where the keyboard
is: they lead the fingertip onto five keys, and the computer says which ones went down. That gives the place of all the others.

The computer also says when a key goes down. So the arm knows what is there so far, and takes back what it got wrong.
"""
import ctypes
import json
from itertools import chain
from os.path import commonprefix

import numpy as np

from hands import Refused, Stopped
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
FAST = 30  # deg/s. On the real arm that is 1.3 s a key
TRIES = 10  # presses for one character, before it gives up
DOZY = 2  # presses at the start of a text that may go unheard, because the keyboard was asleep
STICKY = "write: Windows' Sticky Keys is off, and with one finger it needs that for capitals and signs like ? ! @ : . Press Shift five times and say yes"


def typed(text, shift, key):
    """What a computer with Sticky Keys on makes of a key that goes down: its text after that, and Shift. That is 1 while it waits for the
    next key, and 2 once it has been tapped twice: then it stays, until it is tapped again."""
    if key == SHIFT:
        return text, (shift + 1) % 3
    if key == "\b":
        text = text[:-1]
    elif key in KEYS:
        text += {k: c for c, k in SHIFTED.items()}.get(key, key) if shift else key
    return text, 2 * (shift == 2)


def name(key):
    return "the space bar" if key == " " else key.upper()


def apart(key, other):
    """How far another key is from the middle of this one: across and down, in keys. Of a wide one its nearest part counts."""
    (x, y, _), (x2, y2, wide) = KEYS[key], KEYS[other]
    return np.array([x2 - x - np.clip(x2 - x, (1 - wide) / 2, (wide - 1) / 2), y2 - y])


class Keyboard:
    """This computer's own, through Windows."""

    def __init__(self):
        self.ask, self.down = ctypes.windll.user32, set()
        self.names = {self.ask.VkKeyScanW(ord(key)) & 255: key for key in KEYS if key != SHIFT} | {0xA0: SHIFT, 0xA1: SHIFT}

    def pressed(self):
        """Which keys have gone down since the last time this was asked. One that isn't in KEYS goes by Windows' number for it.
        `down` has the ones that still are."""
        now, was = {n: self.ask.GetAsyncKeyState(n) for n in range(8, 255) if n != 0x10}, self.down  # 0x10 is either Shift once more
        self.down = {self.names.get(n, n) for n, state in now.items() if state & 0x8000}
        return {self.names.get(n, n) for n in now if now[n] & 1} | self.down - was  # another program can use up the 1, by asking too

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
        """keyboard: a Keyboard, or the simulated one of table.py. file: where to keep what it has been shown. stop(key): stops the arm,
        since that key went down and it can't have been the arm."""
        self.hands, self.keyboard, self.file, self.stop = hands, keyboard, file, stop
        self.map, self.at, self.slip = None, None, np.zeros(2)
        if file.exists():
            self.map = np.array(json.loads(file.read_text()))  # mm = map @ [1, across, down]

    def place(self, key):
        """Where the fingertip is when that key goes down (mm)."""
        return self.map @ [1, *KEYS[key][:2]]

    def plan(self):
        """The arm at every key. That takes a few seconds, so press() only moves a little from there."""
        h = self.hands
        tips = [(x, y, z - h.high(x, y)) for x, y, z in map(self.place, KEYS)]
        rows, _ = h.either(lambda _: tips, np.degrees(np.arctan2(self.map[1, 1], self.map[0, 1])), free=0)  # the fingertips' thin side across
        self.at = dict(zip(KEYS, rows))

    def beside(self, q, to):
        """The arm with its tip at `to` (mm), a little way from where q has it."""
        fk = lambda q: self.hands.kin.fk(q)[0]
        for _ in range(2):
            q = q + np.linalg.pinv(np.array([fk(q + d) - fk(q) for d in np.eye(5)]).T) @ (to - fk(q))
        return q

    def reach(self):
        """To where somebody can take hold of it."""
        yield from self.hands.jaw(0)
        yield from self.hands.go(self.hands.line([(200, 0, 100)], -90)[0])

    def learn(self, say):
        """Gives way to a person's hands until they have pressed every key of SHOW with the fingertip."""
        h, tips = self.hands, {}
        self.keyboard.pressed()  # what went down before this doesn't count
        for goals in compliant(h.bus, h.kin):
            yield goals
            new, tip = self.keyboard.pressed() & set(SHOW), h.tip()
            for key in new - set(tips):
                if tip[2] - h.high(*tip[:2]) > 90:  # no keyboard is that high
                    say(f"write: {name(key)} went down, but the arm's tip was up in the air. Press it with the tip")
                    continue
                tips[key] = tip
                say(f"write: got {name(key)}. " + (f"Now {', '.join(name(k) for k in SHOW if k not in tips)}" if len(tips) < len(SHOW) else ""))
            for key in self.keyboard.down & set(tips):
                tips[key] = tip  # held down, it is surely there: what the arm reads comes a tenth of a second late
            if len(tips) == len(SHOW) and not self.keyboard.down:
                break
        say("write: that's all of them. Let go of it now")
        yield from h.wait(2)
        keys, tips = np.array([[1, *KEYS[key][:2]] for key in tips]), np.array([*tips.values()])
        here = np.linalg.lstsq(keys, tips, rcond=None)[0].T
        off, pitch = np.linalg.norm(keys @ here.T - tips, axis=1).max(), np.linalg.norm(here[:, 1:], axis=0)
        if off > 6 or abs(pitch - 19).max() > 4:
            raise Refused(f"write: those five don't lie like the keys of a US keyboard. One is {off:.0f} mm off, and from key to key it is {pitch[0]:.0f} mm across and "
                          f"{pitch[1]:.0f} down, where 19 is usual. Press them again, each in the middle, with the arm's fingertip")
        self.map, self.at = here, None
        self.keep()
        yield from h.park()

    def keep(self):
        self.file.parent.mkdir(exist_ok=True)
        self.file.write_text(json.dumps(self.map.tolist()))

    def ready(self, text, say):
        """Waits until somebody has clicked where the text should go, and pressed the right arrow key there."""
        self.keyboard.pressed()
        while True:
            yield {}
            if ARROW in self.keyboard.pressed():
                if not self.shiftless(text):
                    break
                say(f"{STICKY}, then press the right arrow key again")

    def shiftless(self, text):
        """Does that need Shift, with Sticky Keys off?"""
        return set(text) & set(SHIFTED) and not self.keyboard.sticky()

    def type(self, text, check):
        """check() is called before each key, and can end it. `there` is what the computer has of the text, however this ends."""
        self.there, self.shift, self.dozy, window, best, tries = "", 0, DOZY, self.keyboard.window(), 0, 0
        yield from self.hands.jaw(0)
        yield from self.hands.wait(1)
        self.keyboard.pressed()  # until here somebody's hand could still be on the keys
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
                raise Refused(f"write: it can't find the key for {c!r} any more. The keyboard has moved, or its cable is out. Next time it will ask to be shown")
            if self.shiftless(c):  # Windows switches it off by itself when Shift goes down together with another key
                raise Refused(STICKY)
            went = yield from self.press(SHIFT if (c in SHIFTED) != bool(self.shift) else SHIFTED.get(c, c))
            tries = 0 if self.dozy else tries + (1 if went else 3)  # it pushes harder every time that nothing goes down

    def heard(self, key, down=True):
        """The keys that have gone down since the last time. key: the one it is after. down: the finger is down there."""
        new = sorted(self.keyboard.pressed(), key=lambda k: k == key)  # of two at once count the wrong one as the first: then both get taken back
        for k in new:
            self.there, self.shift = typed(self.there, self.shift, k)
            if not down or k not in KEYS or abs(apart(key, k)).max() > 1.7:  # that is past the keys around it
                self.stop(k)
                raise Stopped  # at once, or it would move the map for that key
        if new:
            self.dozy = 0
        return new

    def press(self, key):
        """Down until the computer says that a key has gone down, and up. If that was another one, or none, it corrects its map.
        Returns what went down."""
        h, went = self.hands, []
        over, low = (self.beside(self.at[key], self.place(key) - [*self.slip, 0] + [0, 0, z]) for z in (UP, -PRESS))
        for goals in chain(h.go(over, speed=FAST, keep=True), h.wait(.05)):
            yield goals
            self.heard(key, down=False)
        try:
            for goals in chain(h.go(low, .25, keep=True), h.wait(.2)):
                yield goals
                if went := self.heard(key):
                    break
            self.slip += .2 * (h.tip() - self.place(key))[:2]  # pushing, the tip slides a little: so aim that much to the other side
            for goals in h.go(over, .15, keep=True):
                yield goals
                went += self.heard(key)  # one beside it can follow a little later
        finally:
            h.bus.sync_write("Goal_Position", h.goals(over))  # also on a stop, or the key would repeat
            went += self.heard(key)
        if went == [key]:
            return went
        wrong = set(went) - {key}
        for other in wrong:  # away from it, by a quarter of the way to it
            self.map[:, 0] -= self.map[:, 1:] @ apart(key, other) / 4 / len(wrong)
        if not went and self.dozy:
            self.dozy -= 1
            yield from h.wait(1)
        elif not went:  # it didn't get down there
            self.map[2, 0] -= 3
        self.keep()
        if wrong & {"\t", "\n"}:
            raise Refused(f"write: it hit {' and '.join(map(repr, went))} for {key!r}, and Backspace can't take that back. See what it did. If it goes on like that, use moved=True")
        return went
