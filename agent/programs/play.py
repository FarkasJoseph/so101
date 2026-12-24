# Lets the arm play by itself, and records all of it for a model to learn from (../../vla): it puts one of the things on a note, then back on
# the desk, again and again. Some of the picks begin with a miss, so that a model learns how to go on after one. It ends by itself after
# MINUTES, or when too much goes wrong.
THINGS = {"pink eraser": ((633, 633), 12),     # the middle of each of them, as they lie now, and how tall they are (mm). They can't be white, grey
          "blue cap": ((480, 560), 10)}        # or black, or have the colour of the desk, of a note or of each other
NOTES = {"green note": (760, 560)}             # taped to the desk, on all their sides, and nothing lies on them yet
MINUTES, MISS = 15, .3                         # and how many of the picks begin with a miss
SIDES = {"left": ((140, 230), (-75, -47)),     # the other places to put things: mm from the base, and deg to the arm's left. Their names are as
         "middle": ((140, 230), (-47, -18)),   # the picture has them. Not where the folded arm hides them
         "right": ((140, 230), (-18, 10))}
WRIST = (-100, 30)                             # deg: how it may be turned as it takes things. Much further, and a camera on it pulls its cable out
ROOM, APART = 8, 70                            # mm: more on each side of a thing for the fingers, and between the middles of things
BASE = np.array([100, 300])                    # the program works on a map of the desk, 1 pixel per mm, with the arm's base here
import time


def spot(p, high=0):
    "The camera pixel of map point p, `high` mm over the desk."
    x, y = np.array(p, float) - BASE
    return pixel(float(x), float(y), high)


def colours(picture):
    lab = cv2.cvtColor(cv2.GaussianBlur(picture, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)
    return (lab[..., 1:] - 128) * 100 / (lab[..., :1] + 30)               # the same in the light and in a shadow


def there(ab, at):
    x, y = at
    return np.median(ab[y - 4:y + 5, x - 4:x + 5], axis=(0, 1))


def find(picture, name):
    "Where that thing lies: its middle, its sides and how they are turned, on the map."
    corners = np.float32([[100, 100], [100, 500], [400, 500], [400, 100]])
    to_map = cv2.getPerspectiveTransform(np.float32([spot(c, THINGS[name][1] / 2) for c in corners]), corners)
    ab = colours(cv2.warpPerspective(picture, to_map, (450, 600)))
    known = [*looks.values(), np.median(ab, axis=(0, 1)), (0, 0)]         # the things and notes, the desk, and whatever is grey
    nearest = np.argmin([np.linalg.norm(ab - c, axis=2) for c in known], axis=0)
    mask = np.uint8(nearest == list(looks).index(name))
    mask[240:360, :177] = mask[380:] = 0                                  # the folded arm, and the arm's left: things don't go there, but people do
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    blobs = [b for b in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(b) > 100]
    if not blobs:
        raise ValueError(f"I can't find the {name}")
    middle, sizes, turned = cv2.minAreaRect(max(blobs, key=cv2.contourArea))
    at, angle = spot(middle), np.radians(turned)
    lean = mm(at) - mm(at, THINGS[name][1])                               # its side shows too, on the side of the camera
    return middle, np.array(sizes) - np.abs([lean @ [np.cos(angle), np.sin(angle)], lean @ [-np.sin(angle), np.cos(angle)]]), turned


def deg(p):
    "The way from the base to map point p."
    return np.degrees(np.arctan2(*(p - BASE)[::-1]))


def wrist(rect):
    "How the wrist is turned to take that across its narrow side. Up to 25 deg askew, if it can't turn that far."
    middle, sizes, turned = rect
    return np.clip((turned + 90 * (sizes[0] > sizes[1]) - deg(middle) + 125) % 180 - 125, *WRIST)


def ends(rect, high):
    "Where the fingers go: ROOM away from the middles of its two long sides."
    way = np.radians(deg(rect[0]) + wrist(rect))
    out = (min(rect[1]) / 2 + ROOM) * np.array([np.cos(way), np.sin(way)])
    return spot(rect[0] - out, high / 2), spot(rect[0] + out, high / 2)


def free(p, name, lie):
    "Is there room for that thing at map point p?"
    return all(np.linalg.norm(p - q) > APART for other, q in lie.items() if other != name)


def somewhere(lie, side):
    "A spot on the bare desk."
    for _ in range(300):
        r, angle = rng.uniform(*SIDES[side][0]), np.radians(rng.uniform(*SIDES[side][1]))
        p = BASE + [r * np.cos(angle), r * np.sin(angle)]
        if all(np.linalg.norm(p - q) > APART for q in [*lie.values(), *notes.values()]):
            return p


def beside(a, b, sizes, others):
    "The same two points, moved so far that the jaws shut on nothing right beside the thing. None if something else is there."
    p, q = [np.array(mm(x)) for x in (a, b)]
    across = (q - p) / np.linalg.norm(q - p)
    way, far = [(across, min(sizes) / 2 + 32), (across[::-1] * [-1, 1], max(sizes) / 2 + 14)][rng.integers(2)]
    off = way * (far + rng.uniform(0, 12)) * rng.choice([-1, 1])
    if all(np.linalg.norm(BASE + (p + q) / 2 + off - o) > 50 for o in others):
        return [pixel(*(x + off)) for x in (p, q)]


picture = look()
looks = {name: there(colours(picture), at) for name, at in {**{n: at for n, (at, _) in THINGS.items()}, **NOTES}.items()}
notes = {name: BASE + mm(at) for name, at in NOTES.items()}
for name, (at, high) in THINGS.items():
    if np.linalg.norm(find(picture, name)[0] - BASE - mm(at, high / 2)) > 30:
        raise SystemExit(f"I can't tell the {name} from the rest: take one in another colour")
rng = np.random.default_rng()
end, good, bad, wrong = time.monotonic() + 60 * MINUTES, 0, 0, 0
example = None
while time.monotonic() < end and wrong < 8:           # in a row
    try:
        picture = look()
        lie = {}
        for name in THINGS:
            try:
                lie[name] = np.array(find(picture, name)[0])
            except ValueError as error:
                print(error)
        for note, at in notes.items():
            if free(at, "", lie) and np.linalg.norm(there(colours(picture), NOTES[note]) - looks[note]) > 15:
                if example:
                    example.forget()                  # it may show the note being carried off
                raise SystemExit(f"the {note} isn't where it was: tape it down flat, on all its sides, and start again")
        example = None
        name = str(rng.choice(list(lie)))
        high = THINGS[name][1]
        sides = {side: p for side in SIDES if (p := somewhere(lie, side)) is not None}
        goals = {note: at for note, at in notes.items() if free(at, name, lie)}
        if not goals or min(np.linalg.norm(lie[name] - at) for at in notes.values()) < 40 or rng.random() < .25:      # it lies on a note, or for a change
            goals = sides
        to = str(rng.choice(list(goals)))
        rect = find(picture, name)
        where = ends(rect, high)
        off = rng.random() < MISS and beside(*where, rect[1], [q for other, q in lie.items() if other != name])
        if off:
            miss(*off, spot(goals[to]) if rng.random() < .5 else None)        # half of them go on to there with nothing
        turn = deg(goals[to]) - deg(lie[name])        # the wrist stays as it is: that is less to learn
        if to in SIDES:
            turn += rng.uniform(*WRIST) - wrist(rect)
        example = demo(f"put the {name} on the {to}", "play", fresh=not off)
        with example:
            if off:
                drop()                                # opens the jaws and goes up
            pick(*where, high)
            place(spot(goals[to]), turn=float(turn))
        off = np.linalg.norm(find(look(), name)[0] - goals[to])
        if off > 25:
            raise ValueError(f"the {name} ended {off:.0f} mm away from there")
        good, wrong = good + 1, 0
    except Exception as error:
        print("That didn't work:", error)
        hot = " C:" in str(error)
        bad, wrong = bad + 1, wrong + (not hot)
        if example:
            example.forget()
        try:
            p = next(iter(sides.values()))            # it may still hold it
            place(spot(p), turn=float(deg(p) - deg(lie[name])))
        except Exception:
            drop()
        wait(300 if hot else 2)
print(f"{good} good ones and {bad} that went wrong")
