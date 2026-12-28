"""The short moves that brain.py chooses from. Each does one thing with something that has a number on the desk's list, says what came of it, and raises an error in
plain words if that didn't work. None decides what comes next. server.py runs this file in the world of its programs, so reach(), jaws() and the moves are at hand here.
"""

import contextlib

from record import Known

LEANS = 3.5  # deg: what leans more than that as the jaws open often falls over. Under 4 deg 3 of 33 dominoes did on film, from 4 to 7 deg 8 of 18, and beyond that all 8
ABOVE = 16  # mm over the desk: from there the small model sets a thing down by its eyes. The real hand hangs lower than its servos say, so by them alone it presses the thing on the desk, and that springs as the jaws open


class No(RuntimeError):
    """A move that can't be done as things are, and what until() can do about that. by: the number of what is in the way. helps: a function that puts it right."""
    def __init__(self, why, by=None, helps=None):
        super().__init__(why)
        self.by, self.helps = by, helps


def numbered(n):
    if n not in desk.things:
        raise RuntimeError(f"nothing has the number {n} now. There are: {', '.join(map(str, desk.things)) or 'none'}")
    if type(desk.things[n]) is dict:
        desk.things[n] = Known(desk.things[n])
    return desk.things[n]


def empty():
    if hands.holding():
        raise RuntimeError("it still holds something: lay() that down first, or into()")


def bearing(x, y):
    return np.degrees(np.arctan2(y, x))


def see(x=None, y=None):
    "Looks, and puts the numbered list right. see(): the arm folds out of the way for the camera above the desk, which sees to 27 cm out. see(x, y): the hand goes over that place for the wrist's camera, which sees some 12 cm around it."
    if hands.holding() and desk.held and desk.held[0].get("up"):
        raise RuntimeError("it still holds that upright on the desk, and would take it along: let_go(), tilt() or lay() first")
    wake()
    if x is None:
        return survey(wrist=False)
    reach(*pol(np.clip(np.hypot(x, y) - 60, 150, 285), np.clip(bearing(x, y), -60, 90), 130))
    known = {id(t) for t in desk.things.values()}
    survey()
    desk.near = {n for n, t in desk.things.items() if id(t) not in known and t["whole"] and np.hypot(t["x"] - x, t["y"] - y) < 60}, hands.clock.perf_counter()  # what it has just seen well, and when


def closely(*ns):  # after a look at them from near, unless it has just had one: they may be a bit elsewhere than was thought
    were = {n: numbered(n) for n in ns}
    x, y = np.mean([(t["x"], t["y"]) for t in were.values()], axis=0)
    if not desk.near or not {*ns} <= desk.near[0] or hands.clock.perf_counter() - desk.near[1] > 10:
        others = {*desk.things}
        see(x, y)
        for n, was in were.items():  # it may have got another number, if it lies further off than the list allows for
            now = [k for k, t in desk.things.items() if k not in others and t["name"] == was["name"] and np.hypot(t["x"] - was["x"], t["y"] - was["y"]) < 80]
            if n not in desk.things and len(now) == 1:
                desk.things[n] = desk.things.pop(now[0])
    if not all(n in desk.things for n in ns):
        raise No("from near, that isn't where it was thought to be. The list is right now", helps=lambda: None)
    return [desk.things[n] for n in ns]


def name(n, what, stands=None):
    "Tells the arm what number n really is, if the list calls it something else or doesn't know it. For what you see but has no number, n is the place (x, y) of its middle: it gets one then. From then on the arm knows what such a thing looks like. stands=True or False: if it's only wrong about whether that stands on its end."
    what, _, how = what.partition(",")  # "domino, stands on its end" is no name: every flat one that looks like it would be called that from then on
    stands = "stands" in how if how and stands is None else stands
    t = None
    if isinstance(n, (tuple, list)):
        see(*n)
        x, y = n
    else:
        t, = closely(n)
        x, y = t["x"], t["y"]
    if not t or stands is None or t["name"] != what:
        named(x, y, what)
        survey()
    if t and stands is not None and n in desk.things and bool(desk.things[n].get("stands")) != stands:
        desk.told(n, stands)


def shape(n, parts, top=None):
    "Says what number n is made of, for what you imagine: its parts along it from its foot to its top, like [('round', 34, 84), ('round', 28, 21)] for a bottle and its cap: round or square, how wide, and how long, in mm. Without that it is one square block. top: where its top end points, in deg if it lies, or 'down' if it stands on its head. The arm keeps track of that from then on."
    t = numbered(n)
    t["parts"] = [(kind, wide, (more or [wide])[0], long) for kind, wide, *more, long in parts]
    t["long"], t["wide"], t["high"] = sum(p[3] for p in t["parts"]), max(p[1] for p in t["parts"]), max(p[2] for p in t["parts"])
    if top in ("up", "down"):
        t["top"] = top
    elif top is not None:
        t["turn"] = top
    shaped(t["name"], t["parts"])


def hold(n, how="across"):
    "Takes number n off the desk and lifts it. how: 'across' its narrow side, or by its 'ends', which works when something lies along its side. hold([3, 4]) takes two that lie side by side at once."
    several = [*n] if isinstance(n, (list, tuple)) else [n]
    empty()
    things = closely(*several)
    if things[0].get("stands"):  # from above, by the two narrow sides of its foot
        things, how = [things[0] | dict(long=things[0]["wide"], wide=things[0]["high"], high=things[0]["long"], stands=False)], "ends"
    (x, y), (a, b), turn = cv2.minAreaRect(np.concatenate([cv2.boxPoints(((t["x"], t["y"]), (t["long"], t["wide"]), t["turn"])) for t in things]).astype(np.float32))
    long, wide, turn = (a, b, turn) if abs((turn - things[0]["turn"] + 90) % 180 - 90) < 45 else (b, a, turn + 90)  # as they lie, so that the jaws close over all of them
    one = things[0] if len(things) == 1 else things[0] | dict(x=x, y=y, long=long, wide=wide, turn=turn, beside=[])
    if len(things) > 1 and wide > 66:
        raise RuntimeError(f"together they are {wide:.0f} mm wide, and the jaws only get around 66")
    try:
        read = lift_flat(one, [o | dict(turn=one["turn"]) if o.get("open") else o for k, o in desk.things.items() if k not in several], (how == "ends",))
    except RuntimeError as no:
        if np.hypot(one["x"], one["y"]) > 305:
            raise No(f"{no}. So far out pull({n}) helps: it brings it nearer first", helps=lambda: pull(n))
        if np.hypot(one["x"], one["y"]) < 130:
            raise No(f"{no}. So near to the base outwards({several[0]}) helps: it pushes it further out first", helps=lambda: outwards(several[0]))
        beside = {k: apart for k, o in desk.things.items() if k not in several and not o.get("stands") and not o.get("open") and (apart := np.hypot(o["x"] - one["x"], o["y"] - one["y"])) < 70}
        if not beside or "get around" not in str(no):
            raise
        raise No(f"{no}. What lies beside it, number {min(beside, key=beside.get)}, has to go first", by=min(beside, key=beside.get))
    want = one["long"] if how == "ends" else one["wide"]
    if read <= want - 12 and len(things) > 1:  # it has lost the others
        several, things, one, want, desk.near = several[:1], things[:1], things[0], things[0]["long" if how == "ends" else "wide"], None
        print(f"only has one of them, and takes it for number {several[0]}. The others still lie on the desk")
    shut = np.radians(hands.held.turn)
    askew = ((0 if how == "ends" else 90) - one["turn"] + hands.held.turn + 90) % 180 - 90
    if abs(askew) < 12 or abs(read - want) > 5:
        askew = 0  # else the jaws have turned it as they closed, until its sides lay flat against them
    slid = (hands.grasp(hands.taken)[0][:2] - (one["x"], one["y"])) @ (-np.sin(shut), np.cos(shut))  # they may have hold of it beside its middle
    turned = lambda dx, dy: (dx * np.cos(shut) + dy * np.sin(shut), dy * np.cos(shut) - dx * np.sin(shut) - slid)
    desk.held = [desk.things[k] | dict(rel=t["turn"] - hands.held.turn + askew, off=turned(t["x"] - one["x"], t["y"] - one["y"])) for k, t in zip(several, things)]
    for k in several:
        del desk.things[k]
    desk.tries.append(dict(move="hold", name=one["name"], how=how, far=np.hypot(one["x"], one["y"]), wide=read, expected=want, beside_middle=slid, askew=askew))
    print(f"holds number {' and '.join(map(str, several))}, {read} mm wide between the jaws" + f". It should be {want:.0f} there, so it may be something else, or only a part of it" * (abs(read - want) > 5))


def lay(x, y, turn=0):
    "Lays what it holds down with its middle at (x, y). turn: which way its long side points then, in deg from straight ahead towards the arm's left."
    if not hands.holding():
        raise RuntimeError("it holds nothing")
    wide, rel = hands.width(), desk.held[0]["rel"] if desk.held else 90
    a, b = np.mean([t["off"] for t in desk.held], axis=0) if desk.held else (0, 0)
    placed = lambda a, b: np.array([a * np.cos(way) - b * np.sin(way), a * np.sin(way) + b * np.cos(way)])
    at = np.array([x, y], float)
    for _ in range(2):  # where the hand has to go for that
        roll = min((turn - rel - bearing(*at) + 132) % 180 - 132, 46)
        way = np.radians(bearing(*at) + roll)
        at = (x, y) - placed(a, b)
    reach(*at, 70, 0, roll)
    feel(*at, 5, 0, roll)
    if not hands.holding():
        desk.held = []
        raise RuntimeError("it has lost it on the way")
    jaws(min(wide + 12, 66))
    reach(*at, 90, 0, roll)
    now = []
    for t in desk.held:
        tx, ty = map(float, at + placed(*t["off"]))
        now.append(desk.add({k: v for k, v in t.items() if k not in ("rel", "off", "up", "inhand")} | dict(x=tx, y=ty, turn=float(np.degrees(way) + t["rel"]), beside=[])))
    desk.held = []
    print("let go of it" + f". It lies there as number {' and '.join(map(str, now))} now" * bool(now))


def free(x, y, way):  # the nearest place to that one where the hand points straight down and nothing lies, and not in the strip that goes out from the base at way (deg)
    good = [p for r in range(170, 251, 20) for w in range(-50, 81, 5) if abs((p := pol(r, w, 0)[:2])[1] * np.cos(np.radians(way)) - p[0] * np.sin(np.radians(way))) > 45
            and all(np.hypot(p[0] - t["x"], p[1] - t["y"]) > 45 + max(t["long"], t["wide"]) / 2 for t in desk.things.values())]
    if not good:
        raise RuntimeError("there is no free place to lay it down nearer to the arm")
    return min(good, key=lambda p: np.hypot(p[0] - x, p[1] - y))


def fingertips():
    "Where the two fingertips are now, (x, y, z) in mm, z over the desk: first the one that stays still, then the one that moves as the jaws open. That one swings on an arc, so wide open it is higher. To press or push with it, move the hand by as much as it is off."
    wait(0)  # until it is where reach() has sent it
    q, tip = hands.at(), hands.tip()
    ends = [tip, tip + hands.across(q, max(0, hands.width()))]
    return [(round(float(x)), round(float(y)), round(float(z - hands.high(x, y)))) for x, y, z in ends]


def rim(cup):  # where the rim of that open thing of the list is, (x, y), by the wrist's camera from over it, and how high the hand is there
    at = np.array([cup["x"], cup["y"]])
    for over in (135, 120, 105):
        try:
            reach(*at * (1 - 25 / np.hypot(*at)), over, roll=0)  # from there that camera sees all of it
            break
        except Exception:
            if over == 105:
                raise
    return ring(*at, cup["wide"], cup["high"]), over


def into(n):
    "Lets go of what it holds over the open thing number n, a cup for example."
    cup, wide = numbered(n), hands.width()
    if not hands.holding():
        raise RuntimeError("it holds nothing")
    at, over = rim(cup)
    cup["x"], cup["y"] = at = at or (cup["x"], cup["y"])  # a finger or the cable may have pushed it since the last look
    reach(*at, cup["high"] + 14, roll=0)
    jaws(min(wide + 22, 66))
    reach(*at, over, roll=0)
    cup["holds"], desk.held = cup.get("holds", 0) + len(desk.held), []
    print(f"let go over number {n}")


def aimed(x, y):  # where the hand has to think that it is, to be at (x, y) that far out
    return np.array([x, y]) * (1 - desk.astray() / np.hypot(x, y))


def stand(n, x, y, lean=0, careful=False):
    "Takes number n, which lies flat, and stands it up on its end at (x, y), its broad side to the arm. That works 285 to 370 mm out. The hand comes from the arm's side, so what stands there already has to be further out. If the jaws miss it, it looks from nearer and tries that again by itself. lean: how many deg the hand holds its top back towards the arm as it lets go, or away from it if that is below 0: for when it tips over then. careful=True: it ends there, still holding it, so that you can look whether it is upright and clear of the others. Then tilt() or let_go()."
    empty()
    t, = closely(n)
    if not t["name"]:
        raise RuntimeError(f"it doesn't know what that is. If you do, tell it with name({n}, ...)")
    for k, o in desk.things.items():
        if o.get("stands") and (apart := np.hypot(o["x"] - x, o["y"] - y)) < 15:
            if apart < 8:
                raise RuntimeError(f"number {k} stands at ({o['x']:.0f}, {o['y']:.0f}), so near to that place that it would be knocked over")
            x, y = o["x"] + (x - o["x"]) * 16 / apart, o["y"] + (y - o["y"]) * 16 / apart
            print(f"that is too near to number {k}, which stands at ({o['x']:.0f}, {o['y']:.0f}): it goes to ({x:.0f}, {y:.0f})")
    for k, o in desk.things.items():
        a, dx, dy = np.radians(o["turn"]), x - o["x"], y - o["y"]
        if k != n and not o.get("stands") and abs(dx * np.cos(a) + dy * np.sin(a)) < o["long"] / 2 + 8 and abs(dy * np.cos(a) - dx * np.sin(a)) < o["wide"] / 2 + 8:
            raise No(f"number {k} lies there: it would come down on that", by=k)
    way, up = np.array([x, y]) / np.hypot(x, y), [(o["x"], o["y"]) for k, o in desk.things.items() if k != n and o.get("stands")]
    for more in (0, 3, 6, 9):  # so near to the arm the hand can't be held level: then a bit further out
        at = (x, y) + more * way
        for high in (110, 42):  # can it get there, and also up again? Else it says so before it has taken anything
            q = hands.pose(aimed(*at), high, 90 + lean, -90, t["wide"] + 15)
        if (hangs := hands.kin.pitch(q) + lean) < LEANS and all(np.hypot(*(at - other)) > 13 for other in up):
            break
    else:
        raise RuntimeError(f"so near to the arm the hand can't be held level, and it would stand leaning by {hangs:.0f} deg: 285 mm out is the nearest")
    if more:
        x, y = at
        print(f"so near to the arm the hand can't be held level: it goes {more} mm further out")
    lying = {k: (o["x"], o["y"], hands.high(o["x"], o["y"]), o["turn"], o["long"], o["wide"], o["high"], False) for k, o in desk.things.items() if k != n and not o.get("stands") and not o.get("open")}
    if under := [k for k, near in zip(lying, hands.around.near(q, t["wide"] + 15, lying.values(), None)) if near < -2]:  # what it only brushes far behind doesn't hold its foot off the desk
        raise No(f"the level hand would come down on number {under[0]} there: that has to go elsewhere first", by=under[0])
    by_cup = any(o.get("open") and np.hypot(o["x"] - t["x"], o["y"] - t["y"]) < o["wide"] / 2 + 50 for o in desk.things.values())  # a finger would come down on its rim
    out = np.array(pol(1, bearing(t["x"], t["y"]), 0)[:2])
    a = np.radians(t["turn"])
    grip = np.hypot(t["x"], t["y"]) + max(0, 41.5 - t["long"] / 2) * abs(out @ (np.cos(a), np.sin(a)))  # how far out the hand will take it, near its outer end
    if by_cup or hands.slant(grip * out, (x, y), t["wide"]) > 2:  # or from there it would stand askew, and fall. So first it goes elsewhere
        hold(n)
    for again in (False, True):
        if hands.held:
            lay(*free(t["x"], t["y"], bearing(x, y)), bearing(x, y))
            n = max(desk.things)
            t, = closely(n)
        up = missed = None
        try:
            up = stand_up(t["name"], t, aimed(x, y), swing=-1, lean=lean, stay=True, over=0 if lean or careful else ABOVE)
        except Exception as no:
            if again or hands.held:
                raise
            missed = no
        finally:  # it may also be broken off on the way
            if hands.held:
                desk.held = [desk.things.pop(n) | dict(rel=90, off=(0, min(0, t["long"] / 2 - 41.5)), up=up and up | dict(n=n))]
        if missed:  # so near its end the hand can't take it there. By its middle it can be laid where that is easier
            print(f"{missed}. Takes it by its middle, and lays it elsewhere first")
            hold(n)
            continue
        if learnt("stand", t) and not (lean or careful):  # that sets it straight itself as it lets go, or keeps it
            try:
                return leave()
            except RuntimeError:
                if again or not hands.holding():
                    raise
                continue  # taken anew it hangs otherwise
        off = plumb()
        if off is None or abs(off) < LEANS:
            break
    if careful:
        return print("it stands on the desk there, and is still held")
    if off is not None and abs(off) >= LEANS:  # if that can't be told it lets go: all of the first eleven such stood, and the look afterwards is sure
        raise RuntimeError(f"it is still held upright there: its top leans {side(off)}, so it would fall over. Look at that, then tilt(), let_go() or lay()")
    leave()


def side(off):
    return f"{abs(off):.0f} deg {'towards' if off > 0 else 'away from'} the arm"


def plumb():  # sets what it holds upright on the desk straight, by the camera at the side: what leans falls over as the jaws open. Returns how far it is off then, None if that can't be told
    up, was = desk.held[0]["up"], 90
    want = up["lean"]
    while True:
        deg = leans(up["o"]["wide"], up["o"]["high"])
        off = None if deg is None else deg - want
        desk.tries.append(dict(move="tilt", name=desk.held[0]["name"], far=np.hypot(up["x"], up["y"]), wanted=want, leans=deg))
        if off is None or abs(off) < 2.5 or abs(off) > was - 1:  # that far out the hand can't always tilt any further
            if was < 90 and off is not None and abs(off) >= LEANS and sees(f"The {desk.held[0]['name']} between the fingertips stands upright on the desk, its edges along the thin plumb lines."):
                return None  # tilting it hasn't changed what that camera says, so it looks at something else
            return off
        print(f"by the side camera its top leans {side(deg)}")
        was = abs(off)
        try:
            tilt(-off)
        except Exception:
            return off


def tilt(deg):
    "Turns the top of what stand(careful=True) still holds by that many deg towards the arm, or away from it if that is below 0, and sets it down on the desk again."
    up = hands.holding() and desk.held and desk.held[0].get("up")
    if not up:
        raise RuntimeError("it holds nothing that stands on the desk")
    reach(up["x"], up["y"], up["low"] + 12, 90 + up["lean"] + deg)
    up["lean"] += deg
    up["low"] = sink(upright(up["o"]))


def let_go():
    "Opens the jaws where they are. What stand(careful=True) holds upright it leaves standing: it backs off straight, and looks whether it stands."
    if not hands.holding():
        raise RuntimeError("it holds nothing")
    t = desk.held[0] if desk.held else {}
    if not t.get("up"):
        jaws(min(hands.width() + 12, 66))
        desk.held, now = [], [desk.add(o) for o in desk.gone]
        return print("let go of it" + "".join(f". It {'stands' if desk.things[n].get('stands') else 'lies'} there as number {n} now, unless it has fallen" for n in now))
    if hands.tip()[2] > t["up"]["low"] + 25:
        raise RuntimeError("it holds that in the air by now, and it would fall: lay() it down")
    leave(by_hand=True)


def leave(by_hand=False):  # lets go of what stands there. by_hand: whatever a small model would say to that
    t, = desk.held
    up = t["up"]
    if t["high"] > 15:  # as the hand is now: a program may have moved it since stand()
        wait(0)
        (x, y, z), _ = hands.grasp(hands.at())
        up |= dict(x=x, y=y, low=z - hands.high(x, y))
    n, x, y, stands = up["n"], up["x"], up["y"], None
    far = np.hypot(x, y)
    try:
        stands = leave_standing(**{k: v for k, v in up.items() if k != "n"}, by_hand=by_hand)
    finally:
        if not hands.held:  # so it stands there, until something says otherwise: this may have been broken off
            desk.held, part = [], 1 + desk.astray() / far
            desk.things[n] = {k: v for k, v in t.items() if k not in ("rel", "off", "up", "inhand", "seen", "end", "told")} | dict(x=float(x * part), y=float(y * part), turn=bearing(x, y) + 90, stands=True, whole=True, beside=[], by_hand=float(far))
    for r in () if stands else (min(230, far - 75), min(far - 40, 290)):  # the camera at the side can't tell: then by the wrist's, and last from right above it
        reach(*pol(r, bearing(x, y), 130))
        survey()
        stands = "seen" in desk.things.get(n, ())
        if stands or n not in desk.things:
            break
    desk.tries.append(dict(move="stand", name=t["name"], far=far, lean=up["lean"], stands=bool(stands)))
    print(f"the {t['name']} " + ("stands" if stands else "has fallen over, or can't be seen to stand"))
    if not stands:
        desk.things.pop(n, None)
        fell = [float(np.hypot(o["x"], o["y"]) - far) for o in desk.things.values() if o["name"] == t["name"] and not o.get("stands") and np.hypot(o["x"] - x, o["y"] - y) < 60]
        raise No("it has fallen over there, or can't be seen to stand" + (f". It fell {'away from' if fell[0] > 0 else 'towards'} the arm" if fell and abs(fell[0]) > 12 else ""), helps=lambda: None)


def reaches(t, way):  # how far it reaches from its middle, that way (deg)
    a = np.radians(t["turn"] - way)
    return t["wide"] / 2 if t.get("open") else abs(t["long"] / 2 * np.cos(a)) + abs(t["wide"] / 2 * np.sin(a))  # a cup is round


def nudge(n, dx, dy):
    "Slides number n over the desk by (dx, dy) mm with the closed jaws, to free it from what it touches or to bring it nearer. Nothing may lie on the side that the jaws push from."
    empty()
    t, far, way = numbered(n), np.hypot(dx, dy), bearing(dx, dy)
    at, on, half = np.array([t["x"], t["y"]]), np.array([dx, dy]) / far, reaches(t, way)
    start, end, low = at - on * (half + 18), at + on * (far - half - 7), min(t["high"], 8)  # the hand hangs some 6 mm lower than that. Any lower it sticks to the desk, and then springs off with the thing
    if np.hypot(*start) < 90:
        raise RuntimeError(f"the fingertips would have to come down {np.hypot(*start):.0f} mm from the base, and 90 is the nearest")
    tall = {k: o for k, o in hands.standing()[0].items() if k != n}
    for broad, turn in ((40, way + 90), (16, way)):  # with the broad side of the fingertips, or it turns away from them. Only past what lies close beside it with the narrow one
        hit = [k for k, o in desk.things.items() if k != n and k not in tall and cv2.rotatedRectangleIntersection((((start + end) / 2).tolist(), (far + 23, broad), way), ((o["x"], o["y"]), (o["long"], o["wide"]), o["turn"]))[0]]
        if not hit:
            break
    roll = min((turn - bearing(*start) + 132) % 180 - 132, 46)
    for p in np.linspace(start, end, 4):  # can it get there, and past what is tall?
        hit += [k for k, mm in zip(tall, hands.around.near(hands.pose(p, low, 0, roll, 0), 0, tall.values(), None)) if mm < 2]
    if hit:
        raise RuntimeError(f"the hand would run into number {hit[0]}")
    jaws(0)
    reach(*start, 45, 0, roll)
    stroke([(*start, 45), (*start, low), (*end, low), (*end, 45)], roll=roll, speed=70)
    t.update(x=float(at[0] + dx), y=float(at[1] + dy), whole=False)  # about there, and it may have turned. So any look says it better
    for o in desk.things.values():
        o["beside"] = []
    desk.near = None


def pull(n, to=285):
    "Pulls number n nearer to the arm, to about `to` mm from its base, with the closed fingertips behind its far side. For what lies more than 31 cm out, where hold() and stand() hardly get it. Nothing may lie right behind it or in its way. Looks at the end."
    empty()
    t, = closely(n)
    r, w = np.hypot(t["x"], t["y"]), bearing(t["x"], t["y"])
    half = reaches(t, w)
    far, end = r + half + 12, to + half + 6
    for k, o in desk.things.items():
        if k != n and cv2.rotatedRectangleIntersection((pol(far, w, 0)[:2], (18, 26), w), ((o["x"], o["y"]), (o["long"], o["wide"]), o["turn"]))[0]:
            raise No(f"number {k} lies right behind it, where the fingertips have to come down. So that one has to go first", by=k)
    jaws(0)
    for tilt in range(10, 71, 6):
        try:
            reach(*pol(far, w, 45), tilt)
            reach(*pol(far, w, 12), tilt)
            break
        except Exception as no:
            why = no
    else:
        raise RuntimeError(f"the fingertips don't get behind it: {why}")
    stroke([pol(q, w, z) for q, z in ((far, 12), (far, 4), (end, 4), (end, 45))], tilt=tilt, speed=40)
    t.update(x=float(to * np.cos(np.radians(w))), y=float(to * np.sin(np.radians(w))), beside=[])
    see(t["x"], t["y"])


def outwards(n, to=180):  # pull()'s counterpart, for what lies so near to the base that the hand can't come down on it: pushes it as straight outwards as the fingertips get behind it
    t, = closely(n)
    r, w = np.hypot(t["x"], t["y"]), bearing(t["x"], t["y"])
    for off in sorted(range(-90, 91, 15), key=lambda off: (abs(off), abs(w + off))):
        a = np.radians(off)
        try:
            return nudge(n, *pol(np.sqrt(to ** 2 - (r * np.sin(a)) ** 2) - r * np.cos(a), w + off, 0)[:2])
        except Exception as no:
            why = no
    raise RuntimeError(f"the fingertips don't get behind it: {why}")


def chain(n):  # the numbers of all that falls over with that one: what stands within its reach, and within theirs
    falls = [n]
    for k in falls:
        t = desk.things[k]
        falls += [j for j, o in desk.things.items() if o.get("stands") and j not in falls and np.hypot(o["x"] - t["x"], o["y"] - t["y"]) < t["long"]]
    return falls


def topple(n, toward_arm=True):
    "Pushes over number n, which stands, at its top: towards the arm, or away from it. What stands behind it in a row falls too, like a chain. Looks at the end."
    empty()
    t, falls = numbered(n), chain(n)
    push_over(*aimed(t["x"], t["y"]), back=toward_arm)
    for k in falls:  # the look says how they lie
        del desk.things[k]
    see(*pol(max(np.hypot(t["x"], t["y"]) - 40, 200), bearing(t["x"], t["y"]), 0)[:2])


def pour(n, x, y):
    "Takes the open thing number n by its far rim, empties it over the desk at about (x, y), straight ahead or on the arm's left, and stands it up again on bare desk at the arm's right. Looks at the end, so the list is right then."
    empty()
    if np.abs(hands.at() - hands.home).max() > 10:  # or the hand hides it from the camera above the desk
        see()
    t = numbered(n)
    at = pour_cup(t["name"], t["wide"], t["high"], deg=float(np.clip(bearing(x, y), -8, 42)), look=False)
    see()
    if n not in desk.things or np.hypot(desk.things[n]["x"] - at[0], desk.things[n]["y"] - at[1]) > 60:
        raise No(f"the {t['name']} isn't where I stood it. The list is right now", helps=lambda: None)


def aside(n):
    "Takes number n, which is in the way, to a free place nearer to the arm. If something lies so close beside it that the jaws don't get around it either, it slides it along that until they do."
    t = numbered(n)
    try:
        hold(n)
    except No as no:
        if not no.by:
            raise
        t, o = numbered(n), numbered(no.by)
        off = lambda way: (t["x"] - o["x"], t["y"] - o["y"]) @ np.array(pol(1, way, 0)[:2])  # how far its middle is from the other's, that way
        both = lambda way: reaches(t, way) + reaches(o, way)
        side = max((t["turn"], t["turn"] + 90), key=lambda way: both(way) - abs(off(way)))  # the one along which they lie
        for way in sorted((side, side + 180), key=off, reverse=True):
            try:
                return nudge(n, *pol(both(way) + 20 - off(way), way, 0)[:2])
            except Exception as why:
                print(why)
        raise
    lay(*free(t["x"], t["y"], bearing(t["x"], t["y"])), t["turn"])


def those(name, standing=False):
    "The numbers of all things of that name, or with that word in it, that lie on the desk, by the list as it is at that moment, the nearest to the arm first. standing=True: of those that stand on their end."
    return sorted((k for k, t in desk.things.items() if name in (t["name"], *(t["name"] or "").split()) and bool(t.get("stands")) == standing and not t.get("inhand")), key=lambda k: np.hypot(desk.things[k]["x"], desk.things[k]["y"]))


def nearer(n, mm):
    "The place (x, y) that is that many mm nearer to the arm's base than number n, in one line with it."
    x, y = numbered(n)["x"], numbered(n)["y"]
    part = 1 - mm / np.hypot(x, y)
    return x * part, y * part


def until(which, step, tries=3):
    "The same for one thing after the other, until none is left. which: a function that gives the numbers still to do, by the list as it is then, the one to take first in front, like lambda: those('domino'). step: a function that does one, by its number, like lambda n: (hold(n), into(1)). If one is refused, it clears away what is in the way, or takes another one first, and looks. It ends with an error if so many steps in a row bring nothing, or if the jaws hold something that somebody has to look at."
    from hands import Left
    place = lambda n: np.array([desk.things[n]["x"], desk.things[n]["y"]])
    there = lambda n, places: max((i for i, p in enumerate(places, 1) if np.hypot(*(place(n) - p)) < 15), default=0)  # which of them that is, or 0. A look may give it another number
    least, idle, first, last, stuck, more = len(which()), 0, [], [], set(), 0
    while now := which():
        if hands.enough:  # something else is wanted by now
            raise Left
        n = min(now, key=lambda n: (there(n, last) > 0, -there(n, first)))  # what was in the way last goes first
        at, helped = place(n), False
        try:
            step(n)
        except Exception as no:
            if hands.holding():
                raise
            print(f"until: {no}")
            by, helps = getattr(no, "by", None), getattr(no, "helps", None)
            if helped := by in which() and by not in {n, *stuck}:  # else they are in each other's way
                first.append(place(by))
                stuck.add(n)
            else:
                try:
                    aside(by) if by else helps() if helps else see(*at)
                    helped = bool(by or helps)
                except Exception as also:
                    print(f"until: {also}")
                    see(*at)
                if n not in desk.things:  # it has gone further than that shows
                    see()
            if not helped:
                last.append(at)
        left = len(which())
        if left > len(now) and more < tries:  # some have come to light from under others, or have fallen over. That isn't its fault, but not for ever
            least, more = left + 1, more + 1
        if left < least:
            least, idle, first, last, stuck = left, 0, [], [], set()
        else:
            idle += .5 if helped else 1  # what helps may take a step of its own
        print(f"until: {left} still to do")
        if idle >= tries:
            raise RuntimeError(f"until: the last steps have brought nothing, and {left} are still to do")
