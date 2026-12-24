# Records examples for a model to learn from (../../vla): puts the thing on the note, puts it back somewhere else, and again.
THING, NOTE = (743, 583), (500, 400)     # the middle of each of them, as they lie now. The thing can't be white, grey, black or the
                                         # colour of the desk or the note
ASK = "put the eraser on the note"       # what the model will know it by
HIGH, TIMES = 12, 50                     # how high the thing is (mm), and how many examples to record
FAR, SIDE = (150, 220), (-35, 10)        # where to put it back: mm from the base, and deg to the arm's left. Not where the folded arm hides it
ROOM = 8                                 # mm more on each side of the thing for the fingers to come down in: the model will aim less well than this
BASE = np.array([100, 300])              # the program works on a map of the desk, 1 pixel per mm, with the arm's base here


def spot(p, high=0):
    "The camera pixel of map point p, `high` mm over the desk."
    x, y = np.array(p, float) - BASE
    return pixel(float(x), float(y), high)


def colours(picture):
    return cv2.cvtColor(cv2.GaussianBlur(picture, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 1:].astype(float)   # without how bright it is


def find(colour, high):
    "Where the thing of that colour lies: its middle, its sides and how they are turned, on the map."
    corners = np.float32([[100, 100], [100, 500], [400, 500], [400, 100]])
    to_map = cv2.getPerspectiveTransform(np.float32([spot(c, high) for c in corners]), corners)
    ab = colours(cv2.warpPerspective(look(), to_map, (450, 600)))
    off = np.linalg.norm(ab - colour, axis=2)
    mask = np.uint8(off < np.linalg.norm(ab - np.median(ab, axis=(0, 1)), axis=2))      # nearer to its colour than to the desk's
    mask[240:360, :177] = 0                                                             # the folded arm
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    blobs = [b for b in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(b) > 100]
    if not blobs:
        raise ValueError("I can't find it")
    return cv2.minAreaRect(max(blobs, key=cv2.contourArea))


def ends(rect):
    "Where the fingers go: ROOM away from the middles of its two long sides."
    c = cv2.boxPoints(rect)
    sides = [((c[0] + c[1]) / 2, (c[2] + c[3]) / 2), ((c[1] + c[2]) / 2, (c[3] + c[0]) / 2)]
    a, b = min(sides, key=lambda s: np.linalg.norm(s[0] - s[1]))
    out = (a - b) * ROOM / np.linalg.norm(a - b)
    return spot(a + out, HIGH / 2), spot(b - out, HIGH / 2)


def somewhere():
    "A spot to put it back, away from the note."
    while True:
        r, angle = rng.uniform(*FAR), np.radians(rng.uniform(*SIDE))
        p = BASE + [r * np.cos(angle), r * np.sin(angle)]
        if np.linalg.norm(p - goal) > 80:
            return spot(p)


x, y = THING
thing = np.median(colours(look())[y - 4:y + 5, x - 4:x + 5], axis=(0, 1))
goal = BASE + mm(NOTE)
if np.linalg.norm(find(thing, HIGH / 2)[0] - BASE - mm(THING, HIGH / 2)) > 40:
    raise SystemExit("I can't tell the thing from the arm, the desk or the note: take one in another colour")
rng = np.random.default_rng()
done, wrong, example = 0, 0, None
while wrong < 15:        # in a row
    try:
        lies = find(thing, HIGH / 2)
        off = np.linalg.norm(lies[0] - goal)
        if example:
            if off < 25:
                done, wrong = done + 1, 0
                print(done, "recorded")
            else:
                example.forget()
                print("It didn't end up on the note, so that one doesn't count")
            example = None
        if done == TIMES:
            break
        if off < 80:
            pick(*ends(lies), HIGH)
            place(somewhere())
        else:
            example = demo(ASK)
            with example:
                pick(*ends(lies), HIGH)
                place(spot(goal))
    except Exception as error:
        wrong += 1
        print("That didn't work:", error)
        if example:
            example.forget()
            example = None
        try:
            place(somewhere())      # it may still hold it
        except Exception:
            drop()
        wait(20)                    # a hot servo needs a few of these
print("Recorded:", done)
