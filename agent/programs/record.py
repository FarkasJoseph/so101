# Records examples for a model to learn from (../../vla): puts the thing on the note, puts it back somewhere else, and again.
THING, NOTE = (743, 583), (500, 400)     # a pixel on each of them, as they lie now
ASK = "put the eraser on the note"       # what the model will know it by
HIGH, TIMES = 12, 50                     # how high the thing is (mm), and how many examples to record
FAR, SIDE = (140, 230), (-40, 25)        # where to put it back: mm from the base, and deg to the arm's left. Not where the folded arm hides it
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
        raise SystemExit("I can't find it any more")
    return cv2.minAreaRect(max(blobs, key=cv2.contourArea))


def ends(rect):
    "Where the fingers go: the middles of its two long sides."
    c = cv2.boxPoints(rect)
    sides = [((c[0] + c[1]) / 2, (c[2] + c[3]) / 2), ((c[1] + c[2]) / 2, (c[3] + c[0]) / 2)]
    a, b = min(sides, key=lambda s: np.linalg.norm(s[0] - s[1]))
    return spot(a, HIGH / 2), spot(b, HIGH / 2)


first = colours(look())
thing, note = [np.median(first[y - 4:y + 5, x - 4:x + 5], axis=(0, 1)) for x, y in (THING, NOTE)]
goal = np.array(find(note, 0)[0])
rng = np.random.default_rng()
done = 0
for _ in range(2 * TIMES):
    if done == TIMES:
        break
    try:
        example = demo(ASK)
        a, b = ends(find(thing, HIGH / 2))
        with example:
            pick(a, b, HIGH)
            place(spot(goal))
        lies = find(thing, HIGH / 2)
        if np.linalg.norm(lies[0] - goal) < 25:
            done += 1
            print(done, "recorded")
        else:
            example.forget()
            print("It didn't end up on the note, so that one doesn't count")
        while True:
            r, angle = rng.uniform(*FAR), np.radians(rng.uniform(*SIDE))
            away = BASE + [r * np.cos(angle), r * np.sin(angle)]
            if np.linalg.norm(away - goal) > 80:
                break
        pick(*ends(lies), HIGH)
        place(spot(away), turn=float(rng.uniform(-90, 90)))
    except Exception as error:
        print("That one doesn't count:", error)
print("Recorded:", done)
