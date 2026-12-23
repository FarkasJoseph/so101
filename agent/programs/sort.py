# Puts every coloured cube on the pad of its own colour.
CUBE = 25        # side of a cube, mm
PAD_HIGH = 2     # thickness of a pad, mm
PAD_FIT = 50     # a square of this side (mm) fits in a pad (57 mm), but not in the outline of a cube
BASE = np.array([100, 300])   # the program works on a map of the desk, 1 pixel per mm, with the arm's base here


def spot(p, high=0):
    "The camera pixel of map point p, `high` mm over the desk."
    x, y = np.array(p, float) - BASE
    return pixel(float(x), float(y), high)


def from_above(picture, high):
    "The picture redrawn as a map (hue, saturation, value), true for what is `high` mm over the desk."
    corners = np.float32([[100, 100], [100, 500], [400, 500], [400, 100]])
    seen = np.float32([spot(c, high) for c in corners])
    to_map = cv2.getPerspectiveTransform(seen, corners)
    flat = cv2.warpPerspective(picture, to_map, (450, 600), flags=cv2.INTER_NEAREST)
    return cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)


def alike(hue1, hue2):
    return abs((np.int32(hue1) - hue2 + 90) % 180 - 90) < 10     # hue is a circle: 179 is next to 0


def vivid(hsv):
    return (hsv[..., 1] > 100) & (hsv[..., 2] > 15)


def blobs(mask):
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return [b for b in found if cv2.contourArea(b) > 200]


def squares(mask):
    "What is left of the mask where a pad-sized square fits, turned the way it fits best."
    fits = []
    for angle in range(0, 90, 5):
        corners = cv2.boxPoints(((40, 40), (PAD_FIT, PAD_FIT), angle))
        square = cv2.fillConvexPoly(np.zeros((81, 81), np.uint8), np.int32(corners.round()), 1)
        fits.append(cv2.morphologyEx(mask, cv2.MORPH_OPEN, square))
    return max(fits, key=np.sum)


def find():
    "Looks. Returns pads [(hue, middle)], cubes [(hue, middle, corners)] and a map of all that is coloured."
    picture = look()
    low, top = from_above(picture, 0), from_above(picture, CUBE)
    low[240:360, :177] = 0                                        # the folded arm
    coloured = np.uint8(vivid(low))
    pads, cubes, todo = [], [], coloured.copy()
    while todo.sum() > 200:
        hue = int(np.bincount(low[..., 0][todo > 0]).argmax())    # the commonest colour not done yet
        here = np.uint8(vivid(low) & alike(low[..., 0], hue))
        here_top = np.uint8(vivid(top) & alike(top[..., 0], hue))
        todo[here > 0] = 0

        # Pads. The hull closes the gap that a cube of another colour makes in a pad.
        for blob in blobs(here):
            hull = cv2.fillConvexPoly(np.zeros_like(here), cv2.convexHull(blob), 1)
            for pad in blobs(squares(coloured * hull)):
                middle, (w, h), angle = cv2.minAreaRect(pad)
                pads.append((hue, np.array(middle)))
                cv2.fillConvexPoly(here, np.int32(cv2.boxPoints((middle, (w + 2, h + 2), angle))), 0)

        # Cubes. The map for the desk smears a cube away from the camera, the map for its top towards it.
        # What is coloured in both is just the square it stands on.
        for blob in blobs(here * here_top):
            middle, sides, angle = cv2.minAreaRect(blob)
            if 0.6 * CUBE < min(sides) and max(sides) < 1.3 * CUBE:
                cubes.append((hue, np.array(middle), cv2.boxPoints((middle, sides, angle))))
            else:
                print('Not a single cube, left alone: hue', hue, 'at pixel', spot(middle))
    return pads, cubes, coloured


def near(p, q, mm_apart):
    return np.hypot(*(p - q)) < mm_apart


def move(cube, cubes, target, on):
    "Carries a cube to a map point. Returns whether that worked."
    _, middle, c = cube
    others = [o[1] for o in cubes if o is not cube]

    def room(grip):      # how far the open fingers stay from the other cubes
        return min([np.hypot(*(middle + 2.5 * (f - middle) - o)) for f in grip for o in others], default=0)

    grips = [((c[0] + c[1]) / 2, (c[2] + c[3]) / 2), ((c[1] + c[2]) / 2, (c[3] + c[0]) / 2)]
    for a, b in sorted(grips, key=room, reverse=True):
        try:
            pick(spot(a, CUBE / 2), spot(b, CUBE / 2), CUBE)
            break
        except Exception as error:
            print('Could not pick it up:', error)
    else:
        return False
    try:
        place(spot(target, on), on)
        return True
    except Exception as error:
        print('Could not put it there, so it goes back:', error)
        place(spot(middle))
        return False


def free_spot(coloured):
    "The point within easy reach that is farthest from everything."
    y, x = np.indices(coloured.shape)
    reach = np.hypot(x - BASE[0], y - BASE[1])
    room = cv2.distanceTransform(1 - coloured, cv2.DIST_L2, 5)
    room[(reach < 130) | (reach > 220) | (x < BASE[0] + 60)] = 0
    return np.array(np.unravel_index(room.argmax(), room.shape)[::-1])


def next_move(pads, cubes, full, failed):
    "The next (cube, target, height, pad it fills), or None when nothing is left to do."
    def hopeless(cube):
        return any(near(cube[1], f, 10) for f in failed)

    for cube in cubes:
        for hue, pad in pads:
            if hopeless(cube) or not alike(hue, cube[0]) or any(near(pad, f, 20) for f in full):
                continue
            in_the_way = [o for o in cubes if o is not cube and near(o[1], pad, 45)]
            if not in_the_way:
                return cube, pad, PAD_HIGH, pad
            if not hopeless(in_the_way[0]):
                return in_the_way[0], None, 0, None      # first clear the pad
    return None


full, failed = [], []        # pads that got their cube, places of cubes that would not move
for _ in range(30):          # one cube at a time, with a fresh look before each
    pads, cubes, coloured = find()
    step = next_move(pads, cubes, full, failed)
    if step is None:
        break
    cube, target, on, pad = step
    print('Hue', cube[0], 'to its pad' if pad is not None else 'out of the way')
    if not move(cube, cubes, free_spot(coloured) if target is None else target, on):
        failed.append(cube[1])
    elif pad is not None:
        full.append(pad)

for hue, middle, _ in cubes:
    has_pad = any(alike(hue, p[0]) for p in pads)
    print('Left on the desk: hue', hue, 'at pixel', spot(middle), '' if has_pad else '(no pad of its colour)')
print('Cubes put on their pads:', len(full))
