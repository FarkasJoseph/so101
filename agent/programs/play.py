# Lets the arm play by itself, and records all of it for a model to learn from (../../vla): it puts one of the things on a note, then left or
# right of it, and so on. Some of the picks begin with a miss, so that a model learns how to go on after one. It ends by itself after
# MINUTES, or when too much goes wrong.
THINGS = {"pink eraser": ((633, 633), 12),     # the middle of each of them, as they lie now, and how tall they are (mm). They can't be white, grey
          "blue cap": ((480, 560), 10)}        # or black, or have the colour of the desk, of a note or of each other
NOTES = {"green note": (760, 560)}             # taped to the desk, on all their sides, and nothing lies on them yet
MINUTES, MISS = 15, .3                         # and how many of the picks begin with a miss
DESK = (118, 270), (-80, 35)                   # where things may lie: mm from the base, and deg to the arm's left. Not where people sit
AROUND = {"in front of": 0, "left of": 90, "behind": 180, "right of": -90}     # deg, all as the arm sees it: in front of a note is further away from it
NEXT, FAR = (70, 100), (125, 200)              # mm from the middle of a note: left of it, and far left of it
WRIST = (-100, 25)                             # deg: how it may be turned as it takes things. Much further, and a camera on it pulls its cable out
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


def deg(p):
    "The way from the base to map point p."
    return np.degrees(np.arctan2(*(p - BASE)[::-1]))


def find(picture, name):
    "Where that thing lies: its middle, its sides and how they are turned, on the map."
    corners = np.float32([[140, 160], [140, 380], [400, 380], [400, 160]])
    to_map = cv2.getPerspectiveTransform(np.float32([spot(c, THINGS[name][1] / 2) for c in corners]), corners)
    ab = colours(cv2.warpPerspective(picture, to_map, (450, 600)))
    known = [*looks.values(), np.median(ab, axis=(0, 1)), (0, 0)]         # the things and notes, the desk, and whatever is grey
    nearest = np.argmin([np.linalg.norm(ab - c, axis=2) for c in known], axis=0)
    mask = np.uint8(nearest == list(looks).index(name))
    y, x = np.mgrid[:600, :450] - BASE[::-1, None, None]
    r, angle = np.hypot(x, y), np.degrees(np.arctan2(y, x))
    mask[(r < DESK[0][0] - 25) | (r > DESK[0][1] + 40) | (angle < DESK[1][0] - 15) | (angle > DESK[1][1] + 10)] = 0     # the arm and people
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    blobs = [b for b in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if 100 < cv2.contourArea(b) < 2 * area.get(name, 1e5)]
    if not blobs:
        raise ValueError(f"I can't find the {name}")
    blob = max(blobs, key=cv2.contourArea)
    area.setdefault(name, cv2.contourArea(blob))                          # later something twice as big is a hand
    middle, sizes, turned = cv2.minAreaRect(blob)
    at, angle = spot(middle), np.radians(turned)
    lean = mm(at) - mm(at, THINGS[name][1])                               # its side shows too, on the side of the camera
    return middle, np.array(sizes) - np.abs([lean @ [np.cos(angle), np.sin(angle)], lean @ [-np.sin(angle), np.cos(angle)]]), turned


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


def fits(p, lie):
    "Is that a free place on the desk, that the arm can get to and the camera can see?"
    u, v = spot(p)
    return (DESK[0][0] < np.linalg.norm(p - BASE) < DESK[0][1] and DESK[1][0] < deg(p) < DESK[1][1] and 50 < u < picture.shape[1] - 50
            and 50 < v < picture.shape[0] - 50 and all(np.linalg.norm(p - q) > APART for q in [*lie.values(), *notes.values()]))


def around(lie):
    "A place for each of `left of the note`, `far left of the note` and so on, if there is one."
    goals = {}
    for note, at in notes.items():
        for way, angle in AROUND.items():
            for far, by in ("", NEXT), ("far ", FAR):
                for w in np.radians(angle + rng.uniform(-20, 20, 100)):
                    if fits(p := at + rng.uniform(*by) * np.array([np.cos(w), np.sin(w)]), lie):
                        goals[f"{far}{way} the {note}"] = p
    return goals


def beside(a, b, sizes, others):
    "The same two points, moved so far that the jaws shut on nothing right beside the thing. None if something else is there."
    p, q = [np.array(mm(x)) for x in (a, b)]
    across = (q - p) / np.linalg.norm(q - p)
    way, far = [(across, min(sizes) / 2 + 32), (across[::-1] * [-1, 1], max(sizes) / 2 + 14)][rng.integers(2)]
    off = way * (far + rng.uniform(0, 12)) * rng.choice([-1, 1])
    if all(np.linalg.norm(BASE + (p + q) / 2 + off - o) > 50 for o in others):
        return [pixel(*(x + off)) for x in (p, q)]


picture, area = look(), {}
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
        bare = around(lie)
        goals = {f"on the {note}": at for note, at in notes.items() if free(at, name, lie)}
        if not goals or min(np.linalg.norm(lie[name] - at) for at in notes.values()) < 40 or rng.random() < .25:      # it lies on a note, or for a change
            goals = bare
        to = str(rng.choice(list(goals)))
        rect = find(picture, name)
        where = ends(rect, high)
        off = rng.random() < MISS and beside(*where, rect[1], [q for other, q in lie.items() if other != name])
        if off:
            miss(*off, spot(goals[to]) if rng.random() < .5 else None)        # half of them go on to there with nothing
        turn = deg(goals[to]) - deg(lie[name])        # the wrist stays as it is: that is less to learn
        if to in bare:
            turn += rng.uniform(*WRIST) - wrist(rect)
        example = demo(f"put the {name} {to}", "play", fresh=not off)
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
            p = next(iter(bare.values()))             # it may still hold it
            place(spot(p), turn=float(deg(p) - deg(lie[name])))
        except Exception:
            drop()
        wait(300 if hot else 2)
print(f"{good} good ones and {bad} that went wrong")
