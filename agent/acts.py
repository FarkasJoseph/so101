"""The short moves that brain.py chooses from. Each does one thing with something that has a number on the desk's list, says what came of it, and raises an error in
plain words if that didn't work. None decides what comes next. server.py runs this file in the world of its programs, so reach(), jaws() and the moves are at hand here.
"""

import contextlib

from record import Known, top

LEANS = 3.5  # deg: what leans more than that as the jaws open often falls over. Under 4 deg 3 of 33 dominoes did on film, from 4 to 7 deg 8 of 18, and beyond that all 8
ABOVE = 16  # mm over the desk: from there the small model sets a thing down by its eyes. The real hand hangs lower than its servos say, so by them alone it presses the thing on the desk, and that springs as the jaws open


class No(RuntimeError):
    """A move that can't be done as things are, and what until() can do about that. by: the number of what is in the way. helps: a function that puts it right.
    via: a place where it can go first, for it can be done from there."""
    def __init__(self, why, by=None, helps=None, via=None):
        super().__init__(why)
        self.by, self.helps, self.via = by, helps, via

HELD = "rel", "off", "up", "inhand", "on", "foot"  # what is only true of a thing while the jaws have it, or before they took it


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
    survey()


def sure(t):  # whether a look has shown it well in the last minute, and nothing has come near it since. Then another one shows nothing new
    return bool(t.get("well")) and hands.clock.perf_counter() - t["well"] < 60


def closely(*ns, look=False):  # after a look at them from near, unless it is sure where they are: they may be a bit elsewhere than was thought
    were = {n: numbered(n) for n in ns}
    x, y = np.mean([(t["x"], t["y"]) for t in were.values()], axis=0)
    if look or not all(map(sure, were.values())):
        others = {*desk.things}
        see(x, y)
        for n, was in were.items():  # it may have got another number, if it lies further off than the list allows for
            now = [k for k, t in desk.things.items() if k not in others and t["name"] == was["name"] and np.hypot(t["x"] - was["x"], t["y"] - was["y"]) < 80]
            if n not in desk.things and len(now) == 1:
                desk.things[n] = desk.things.pop(now[0])
    if not all(n in desk.things for n in ns):
        raise No("from near, that isn't where it was thought to be. The list is right now", helps=lambda: None)
    return [desk.things[n] for n in ns]


def name(n, what, stands=None, tipped=None):
    "Tells the arm what number n really is, if the list calls it something else or doesn't know it. For what you see but has no number, or stands elsewhere than the list has it, n is the place (x, y) of its middle, as you see it: the list has it there then. From then on the arm knows what such a thing looks like. stands=True or False: if it's only wrong about whether that stands on its end. tipped: for an open thing like a cup that has fallen over, where its open end points, in deg from straight ahead towards the arm's left, 'down' if it stands upside down, on its open end, or False once it stands on its foot again. In the list that direction is t['turn'], and t['tipped'] is only True. What you say you see stays on the list, also if the cameras can't make it out: move it with desk.things[n]['x'], or take it off with desk.things.pop(n). Returns the number."
    if tipped is not None:
        x, y = n if isinstance(n, (tuple, list)) else (numbered(n)["x"], numbered(n)["y"])
        n, measured = tips(what, x, y, None if tipped is False else tipped)
        t = desk.things[n]
        print(f"number {n} {'lies on its side' if t.get('tipped') else 'stands upside down' if t.get('hollow') else 'stands'} now in the list, at ({t['x']:.0f}, {t['y']:.0f})" + f", its open end towards {t['turn']:.0f}, which is its t['turn']" * bool(t.get("tipped")) + (": measured by the camera above the desk, to some mm" if measured else ", as you say: that camera can't make it out"))
        return n
    what, _, how = what.partition(",")  # "domino, stands on its end" is no name: every flat one that looks like it would be called that from then on
    stands = "stands" in how if how and stands is None else stands
    t = None
    if isinstance(n, (tuple, list)):
        see(*n)
        x, y = n
    else:
        t, = closely(n, look=True)
        x, y = t["x"], t["y"]
    if not t or stands is None or t["name"] != what:
        named(x, y, what)
        survey()
    if not t:
        n = min((k for k, o in desk.things.items() if o["name"] == what), key=lambda k: np.hypot(desk.things[k]["x"] - x, desk.things[k]["y"] - y), default=None)
        if n is None or np.hypot(desk.things[n]["x"] - x, desk.things[n]["y"] - y) > 45:
            n = by_word(x, y, what, bool(stands))
            print(f"the cameras can't make it out there. So the list has it where you say, as number {n}")
    if stands is not None and n in desk.things and bool(desk.things[n].get("stands")) != stands:
        desk.told(n, stands)
    return n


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


SIDES = "same", "over", "flat", "edge", "end", "top", "foot"


def put(n, to, up="same", turn=None):
    "Brings number n to where you want it, resting the way you want it. to: the place (x, y) for its middle, or the number of another thing: on top of that and of what lies there already, or into it if it is open. Something open, like a cup, goes there with all that is in it. up: which side of it is up then: 'same' as now, 'over' for the opposite one, 'flat' or 'edge' for lying on its broad or on its narrow side, 'end' for standing on whichever end, 'top' for standing on its foot, 'foot' for standing upside down. turn: which way its top end points then, in deg from straight ahead towards the arm's left, if that matters (or its other end, unless shape() has said which is which). It works out by itself how to take it, puts it down in between if one grip won't do, and lays aside what is in the way, three things at most. If there is no way it says so before it touches anything, and says what would work."
    import plan
    if up not in SIDES:
        raise ValueError(f"up is one of {', '.join(SIDES)}, not {up!r}")
    if hands.holding() and desk.held and n not in desk.things:  # it has that in its jaws already. Planned is only from the desk
        x, y, _ = hands.tip()
        lay(*free(x, y, bearing(x, y)))
        desk.things[n] = desk.things.pop(max(desk.things))
    empty()
    on = None if isinstance(to, (tuple, list)) else to
    t, = closely(n)
    if t.get("open"):
        if on is not None or up != "same":
            raise RuntimeError("what is open can only be brought to a place on the desk, upright, with all that is in it. pour() empties it")
        for tries in range(4):
            try:
                return carried(n, to)
            except No as no:
                if tries == 3 or no.by is None:
                    raise
                print(no)
                no.helps()
    size, now = (t["long"], t["wide"], t["high"]), (0, -1 if t.get("top") == "down" else 1) if t.get("stands") else (2, 1)
    rod, thin = bool(t.get("parts")) and all(p[0] == "round" for p in t["parts"]), sorted(range(3), key=lambda k: size[k])
    goal = {"same": [now], "over": [(now[0], -now[1])], "top": [(0, 1)], "foot": [(0, -1)], "end": [(0, 1), (0, -1)], "flat": [(thin[0], 1), (thin[0], -1)], "edge": [(thin[1], 1), (thin[1], -1)]}[up]
    if rod and now[0] and goal == [(now[0], -now[1])]:
        raise ValueError("something round has no other side to lie on")
    if rod:
        goal = [*{(2, 1) if f[0] else f for f in goal}]
    if on is not None and on in desk.below(n) and now in goal and turn is None:
        return print(f"number {n} lies on number {on} already")
    failed, helped, pulled, misses, most, via, vias, lower = [], 0, False, 0, 9, None, [], 0
    for tries in range(most):
        if on is not None and numbered(on).get("open"):
            if t.get("stands"):  # hold() is for what lies
                taken(n, t, way_to(n, t, size, now, plan.FACES[:4], free(t["x"], t["y"], bearing(t["x"], t["y"])), None, rod, 0, failed)[0])
            else:
                hold(n)
            return into(on)
        on = max((k for k in desk.things if k != n and on in desk.below(k)), key=lambda k: len(desk.below(k)), default=on)  # on top of what lies on that already
        x, y = via or ((numbered(on)["x"], numbered(on)["y"]) if on is not None else to)
        floor = 0 if on is None or via else top(numbered(on))
        if tries and now in goal and np.hypot(t["x"] - x, t["y"] - y) < (25 if rod and now[0] else 12) and (via or turn is None or now[0] == 0 or abs((t["turn"] - turn + 180) % 360 - 180) < 15 or not t.get("parts") and abs((t["turn"] - turn) % 360 - 180) < 15):
            if not via:
                return print(f"number {n} is there now")
            via = None
            continue
        try:
            steps = way_to(n, t, size, now, goal, (x, y), None if via else turn, rod, floor, failed, vias)
        except No as no:
            if via or no.via and len(vias) < 3:
                via = None if via else no.via
                if via:
                    vias.append(via)
                    print(f"it goes to ({via[0]:.0f}, {via[1]:.0f}) first")
                continue
            if (tries or no.by is not None) and np.hypot(t["x"], t["y"]) > 290 and not pulled:  # nearer in there are more ways to take it. And rather that than that the others have to move
                pulled = True
                with contextlib.suppress(Exception):
                    pull(n)
                    no = None
            while no:  # what stands against that may have something in its way itself
                helped += desk.things.get(no.by, {}).get("on") is None  # what lies on it has to go in any case
                if helped > 3 or not no.helps or tries and not no.by:
                    raise no
                print(f"{no}")
                try:
                    no.helps()
                    no = None
                except No as deeper:
                    no = deeper
            t, = closely(n)
            continue
        s, others = steps[0], {k for k in desk.things if k != n}
        if s.push:
            topple(n, s.push > 0)
            t, now = found(n, t | dict(x=s.x, y=s.y, others=others)), s.face
            t["turn"] = t["turn"] + 180 * (abs((t["turn"] - s.turn + 180) % 360 - 180) > 90)
            continue
        failed.append(s.take)
        done, was = False, now
        try:
            taken(n, t, s, lower)
            now = None
            now = left(n, s, size, rod)
            done = True
        except Exception as no:
            failed.append(s.put)
            if hands.holding():  # it can't let go of it there. So back to where it was
                with contextlib.suppress(Exception):
                    now = left(n, s._replace(put=s.take, face=was, x=t["x"], y=t["y"], turn=t["turn"], via=s.via[::-1]), size, rod)
            if tries == most - 1 or len(failed) > 10 or hands.holding():
                raise
            misses = misses + 1 if "the jaws missed" in str(no) else 0
            if misses and t.get("foot"):  # over the desk nobody knows to the mm how low the hand hangs: once more the same, only lower
                failed.remove(s.take)
                lower += 2
            if misses == 3:
                raise No(f"the jaws have closed on nothing three times where the list has number {n}, at ({t['x']:.0f}, {t['y']:.0f}). So it isn't quite there. See in the pictures where it is, and correct the list", helps=lambda: None)
            print(f"put: {no}")
        if done and len(steps) == 1 and not via and not (rod and now[0]):  # what is round may roll on
            return print(f"number {n} is there now")
        let = dict(desk.things.get(n) or t | dict(x=s.x, y=s.y))
        t = found(n, let | dict(others=others))
        if now is None or (now[0] == 0) != bool(t.get("stands")):  # which side is up can't be seen, but which way it has fallen
            now = (0, 1) if t.get("stands") else fallen(let, t, s, size)
        t["turn"] = t["turn"] + 180 * (abs((t["turn"] - s.turn + 180) % 360 - 180) > 90)  # a look can't tell its two ends apart
    raise No(f"number {n} still isn't there after {tries + 1} grips", helps=lambda: None)


def carried(n, to):  # an open thing goes by its far rim, with all that is in it
    from hands import Refused
    t, (x, y) = numbered(n), map(float, to)
    half, high, off = t["wide"] / 2, t["high"], lambda k: (desk.things[k]["x"] - x, desk.things[k]["y"] - y)
    if by := next((k for k, o in desk.things.items() if k != n and o.get("on") is None and np.hypot(*off(k)) < half + reaches(o, bearing(*off(k))) + 6), None):
        raise No(f"number {by} is in the way there", by=by, helps=lambda: aside(by, to))
    by_rim = lambda at: (np.hypot(*at) + half - 4, bearing(*at))
    try:
        hands.pose(pol(*by_rim(to), 0)[:2], high + 45, 0, 0, 0)
    except Refused:
        raise No(f"its far rim would be {by_rim(to)[0]:.0f} mm out then, and the hand has to get around that") from None
    at = rim(t)[0] or (t["x"], t["y"])
    if rim_beyond(at, t["wide"], high):
        at = pull_cup(*at, 250, high, t["wide"])
        t |= dict(x=at[0], y=at[1])
        at = rim(t)[0] or at
    low = hold_far_rim(at, t["wide"], high)
    (r, b), a = by_rim(to), bearing(*at)
    stroke([pol(245, w, high + 45) for w in np.linspace(a, b, max(2, int(abs(b - a) / 8)))], roll=0, speed=140)  # a full cup slipped out when it swung round fast
    reach(*pol(r, b, high + 45), roll=0)
    feel(*pol(r, b, low), roll=0)
    jaws(22)
    reach(*pol(r, b, high + 50), roll=0)
    t |= dict(x=x, y=y)
    if at := rim(t)[0]:
        t |= dict(x=at[0], y=at[1])
    if not at or np.hypot(at[0] - x, at[1] - y) > 35:  # it swings a little on its rim, so it doesn't come down to the mm
        raise No(f"number {n} isn't where it was set down" + (f", but at ({at[0]:.0f}, {at[1]:.0f})" if at else ""), helps=lambda: None)
    print(f"number {n} stands at ({at[0]:.0f}, {at[1]:.0f}) now")


def found(n, was):  # number n again, after a look at where it was let go of. If it isn't the same any more it has got another number
    far = lambda k: np.hypot(desk.things[k]["x"] - was["x"], desk.things[k]["y"] - was["y"])
    for look in (lambda: see(was["x"], was["y"]), see, None):
        like = [n] if n in desk.things else sorted((k for k, o in desk.things.items() if o["name"] == was["name"] and k not in was.get("others", ()) and far(k) < 130), key=far)
        with contextlib.suppress(Exception):  # it may have gone from there, and the hand doesn't get over every place
            if like:
                desk.things[n] = desk.things.pop(like[0])
                return closely(n)[0]
        with contextlib.suppress(Exception):
            if look:
                look()
    if n in desk.things:
        return desk.things[n]
    raise No(f"number {n} has got lost", helps=lambda: None)


def fallen(was, t, s, size):  # which side of it is up after it hasn't come to rest as that step wanted it. was: where it was let go of
    if s.face[0] or np.hypot(t["x"] - was["x"], t["y"] - was["y"]) < 6:
        return s.face if s.face[0] else (2, 1)
    import plan
    R = plan.rest(s.face, s.turn)
    down = np.array([t["x"] - was["x"], t["y"] - was["y"], 0])
    k = max((1, 2), key=lambda k: abs(R[:, k] @ down))  # that side went to the desk
    return k, -1 if R[:, k] @ down > 0 else 1


def fingers(p):  # which way they point in that pose
    a, w = np.radians(p.tilt), np.arctan2(p.y, p.x)
    return np.array([np.sin(a) * np.cos(w), np.sin(a) * np.sin(w), -np.cos(a)])


def way_to(n, t, size, now, goal, to, turn, rod, floor, failed, vias=()):  # the steps that bring it there, the first of them tried in thought. vias: it has been sent to these places already. Raises No, and says what stands against it, if there is none
    import itertools
    import time
    import plan
    from hands import Refused
    if above := next((k for k, o in desk.things.items() if o.get("on") == n), None):
        raise No(f"number {above} lies on number {n}", by=above, helps=lambda: aside(above, to))
    others = {k: (o["x"], o["y"], hands.high(o["x"], o["y"]) + o.get("foot", 0), o["turn"] + 90 * bool(o.get("stands")), *((o["high"], o["wide"], o["long"]) if o.get("stands") else (o["long"], o["wide"], o["high"])), bool(o.get("open"))) for k, o in desk.things.items() if k != n and not o.get("inhand")}
    at, blocked = (t["x"], t["y"]), []

    def gap(p, o):  # from that place to the edge of what rests there
        d, a = np.subtract(p, o[:2]), np.radians(o[3])
        return max(0, np.hypot(*d) - o[4] / 2) if o[7] else np.hypot(max(0, abs(d @ (np.cos(a), np.sin(a))) - o[4] / 2), max(0, abs(d @ (-np.sin(a), np.cos(a))) - o[5] / 2))

    def room(x, y, z, tilt, shut, wide):  # do the fingertips get down beside it?
        c, out = np.array(pol(1, shut, 0)[:2]), np.array(pol(1, bearing(x, y), 0)[:2]) * np.sin(np.radians(tilt))
        for back in (0, 20, 40) if tilt > 20 else (0,):
            for side in (-1, 1):
                tip = np.array([x, y]) + side * (wide / 2 + 11) * c - back * out
                for k, o in others.items():
                    if z + back * np.cos(np.radians(tilt)) < top(desk.things[k]) and gap(tip, o) < 9:
                        blocked.append(k)
                        return False
        return True
    half = np.array(size) / 2
    alone = lambda p: min((gap(p, o) for o in others.values()), default=999)
    if not floor and (under := [k for k, o in others.items() if gap(to, o) < min(half)]):
        raise No(f"number {under[0]} is there already", by=under[0])
    free = sorted((p for r in (190, 220, 250, 290, 310, 330) for w in range(-50, 86, 9) if alone(p := pol(r, w, 0)[:2]) > 8 + half[0] and plan.outside(*p) < -half[0] - 10),
                  key=lambda p: np.hypot(p[0] - at[0], p[1] - at[1]) + np.hypot(p[0] - to[0], p[1] - to[1]) - 4 * min(alone(p) - half[0], 28))
    spots = [tuple(map(float, p)) for near in (True, False) for p in [p for p in free if (np.hypot(*p) < 270) == near][:5]]
    def falls(x, y, fx, fy):  # is it free where it would come down?
        return plan.outside(1.5 * fx - .5 * x, 1.5 * fy - .5 * y) < -10 and alone((1.5 * fx - .5 * x, 1.5 * fy - .5 * y)) > 22 and all(alone(p) > 14 + min(half) for p in ((x, y), ((x + fx) / 2, (y + fy) / 2), (1.5 * x - .5 * fx, 1.5 * y - .5 * fy)))
    search = lambda fits=room, **k: plan.ways(size, now, t["turn"], at, goal, k.pop("to", to), k.pop("heading", turn), spots=spots, round_=rod, floor=floor, rough=t.get("foot", 0), fits=fits, falls=falls, astray=desk.astray(), either=not t.get("parts"), **k)
    why, lifts, bad, tight = None, False, {5: [], -1: []}, {5: [], -1: []}
    same = lambda p, q: p.tilt == q.tilt and abs(p.roll - q.roll) < 20 and np.hypot(p.x - q.x, p.y - q.y) < 7 and abs(p.z - q.z) < 8
    to_hand = lambda p, face: p and p._replace(**dict(zip("xy", aimed(p.x, p.y, p.tilt, face[0] > 0))), z=max(p.z, 3))
    found = ([s._replace(take=to_hand(s.take, was), put=to_hand(s.put, s.face)) for was, s in zip([now, *(s.face for s in way)], way)] for way in search())
    found = (way for way in found if not way[0].take or not any(same(p, f) for p in (way[0].take, way[0].put) for f in failed))

    def options():  # first with that many mm between the hand and all that lies there
        kept, began = [], time.perf_counter()
        for way in itertools.islice(found, 120):
            kept.append(way)
            yield 5, [*way]
            if time.perf_counter() - began > 2:  # nobody shall wait longer for an answer
                break
        for way in kept:
            if time.perf_counter() - began < 4:
                yield -1, [*way]
    for apart, steps in options():
        if steps[0].take and (any(same(steps[0].take, b) for b in bad[apart]) or any(same(steps[0].put, b) for b in tight[apart])):
            continue
        try:
            face, place, way = now, at, t["turn"]
            for i, s in enumerate(steps):
                if s.take:
                    steps[i] = possible(s, others, size, face, *place, way, apart, t.get("foot", 0) * (i == 0))
                    lifts = True
                face, place, way = s.face, (s.x, s.y), s.turn
            return steps
        except Refused as no:
            why = why or no
            if by := getattr(no, "by", None):
                blocked.append(by)
            lifts = lifts or getattr(no, "at", None) == "put"
            if (where := getattr(no, "at", None)) and i == 0:
                {"take": bad, "put": tight}[where][apart].append(getattr(steps[0], where))
    blocked = [k for k in blocked if k not in desk.below(n) and not (floor and gap(to, others[k]) < min(half))]  # what it lies on can't go first, nor what it shall lie on
    if blocked and (why is None or getattr(why, "by", None)):
        k = max({*blocked}, key=blocked.count)
        raise No(f"{why if why and why.by == k else f'the fingers do not get around number {n}'}. So number {k} has to go first", by=k, helps=None if desk.things[k].get("open") else lambda: aside(k, to))
    far = np.hypot(*at)
    if not len(plan.grips(tuple(size), rod, desk.astray())):
        raise No(f"number {n} is too wide for that: {min(size):.0f} mm whichever way the jaws close on it as a whole, and further open than {plan.WIDEST} mm they squeeze a thing out. What it is made of may be narrower somewhere, or have a wall or a rim to take it by, but that takes a program of your own")
    if not lifts and (why or failed or next(plan.ways(size, now, t["turn"], at, plan.FACES, at, None, round_=rod, most=1), None) is None):  # it can't even take it
        raise No(f"number {n} lies {far:.0f} mm out, where the hand can't take it{' any other way' * bool(failed)} as it lies{f': {why}' if why else ''}", helps=(lambda: pull(n)) if far > 280 else (lambda: outwards(n)) if far < 150 else None)
    would = []
    if turn is not None and next(search(heading=None), None):
        would.append("there if it may point any way")
    spots_too = sorted(((x, y) for r in (200, 240, 290, 320) for w in range(-50, 86, 15) for x, y in [pol(r, w, 0)[:2]] if alone((x, y)) > 8 + half[0]), key=lambda p: np.hypot(p[0] - to[0], p[1] - to[1]))
    began = time.perf_counter()
    for p in [p for p in spots_too if p not in vias and np.hypot(p[0] - to[0], p[1] - to[1]) > 40][:12]:
        if time.perf_counter() - began > 3:
            break
        if way := next(search(to=p, heading=None), None):
            if next(plan.ways(size, way[-1].face, way[-1].turn, p, goal, to, turn, round_=rod, floor=floor, fits=room, astray=desk.astray(), either=not t.get("parts"), most=1), None):
                raise No(f"it can't be brought there in one go{f': {why}' if why else ''}", via=p)
            would.append(f"at ({p[0]:.0f}, {p[1]:.0f})")
            break
    raise No(f"it can't be brought there like that{f': {why}' if why else ''}" + (f". It would work {' or '.join(would)}" if would else ""))


def possible(s, others, size, face, x, y, turn, room, foot):  # that step as the arm can do it with what rests like that there, and with what else is there, that many mm from the hand. Raises Refused if it can't. Nothing moves
    import plan
    from hands import FINGER, Refused
    here = {k: o for k, o in others.items() if np.hypot(o[0] - s.take.x, o[1] - s.take.y) < 160}
    there = {k: o for k, o in others.items() if np.hypot(o[0] - s.put.x, o[1] - s.put.y) < 160}
    wide = min(s.wide + 20, 68)

    def pose(p, up, wide, things):
        q = hands.pose((p.x, p.y), p.z + up, p.tilt, p.roll, wide)
        for (k, o), mm in zip(things.items(), hands.around.near(q, wide, things.values(), None)):
            if mm < (6 if o[6] > max(o[4:6]) else room):  # what stands falls over at a touch, and the list has it some mm off
                no = Refused(f"the hand would touch number {k} there")
                no.by = k
                raise no
        return q
    half, held = np.array(size) / 2, lambda q: (hands.kin.fk(q)[0] + (s.wide / 2 + FINGER) * hands.turn()[:, 0], hands.turn())
    try:
        q = pose(s.take, 0, wide, here)
        if s.take.tilt < 20 and hands.hangs((s.take.x, s.take.y), s.take.tilt, s.take.roll, s.wide) > 2 * half[face[0]] - 5:
            raise Refused("there the moving finger would close over it, not on it")
        p, R = held(q)
        corners = (np.array(np.meshgrid(*[(-h, h) for h in half])).reshape(3, -1).T @ plan.rest(face, turn).T + (*aimed(x, y, s.take.tilt, face[0] > 0), hands.high(x, y) + foot + half[face[0]]) - p) @ R  # as the hand has them then
        lift = next(q for q in (hands.posed((s.take.x, s.take.y), s.take.z + up, s.take.tilt, s.take.roll, s.wide) for up in (90, 70, 50)) if q is not None)
        hands.path(q, lift)
    except (Refused, StopIteration) as no:
        no = no if isinstance(no, Refused) else Refused("it can't lift it there")
        no.at = "take"
        raise no
    try:
        pose(s.put, 0, min(s.wide + 10, 68), there)
        if any(hands.posed((s.put.x * k, s.put.y * k), s.put.z, s.put.tilt, s.put.roll, s.wide) is None for k in (.97, 1.03)):
            raise Refused("that is at the very edge of where the hand gets to")
        over = next((q for q in (hands.posed((s.put.x, s.put.y), high, s.put.tilt, s.put.roll, s.wide) for high in over_it(s.put)) if q is not None), None)
        if over is None:
            raise Refused("it can't come down there from above")
        hits = None
        for via in ((), [plan.Pose(*pol(200, bearing(p.x, p.y), 150), p.tilt, p.roll) for p in (s.take, s.put)]):  # straight there, or further up and nearer to the base
            rows, ways = [lift], []
            for p in via:
                for tilt in (p.tilt, 60, 45, 30, 15, 0):
                    if (q := hands.posed((p.x, p.y), p.z, tilt, p.roll, s.wide)) is not None:
                        rows.append(q)
                        ways.append(p._replace(tilt=tilt))
                        break
            try:
                path = [lift, *(q for a, b in zip(rows, [*rows[1:], over]) for q in hands.path(a, b))]
            except Refused as no:
                hits = hits or str(no)
                continue
            if not (hits := brushes([a + (b - a) * u for a, b in zip(path, path[1:]) for u in np.linspace(0, 1, 25)], corners, held, others)):
                return s._replace(via=ways)
        raise Refused(hits)
    except Refused as no:
        no.at = "put"
        raise


def brushes(rows, corners, held, others):  # what something in the jaws would touch at these joint angles, if anything. corners: of it, as the hand has them. held(q): where the hand is then
    import plan
    most = None
    for q in rows:
        p, R = held(q)
        X, Y, Z = (p + corners @ R.T).T
        beyond = plan.outside(X, Y).max()
        most = max(beyond, 20) if most is None else most  # it may lie there already. And that line is for the hand, which is broader: what it holds may stick out over it a little
        if beyond > most + 2:
            return "what it holds would run into what stands around the desk"
        for k, o in others.items():
            foot, a, long, broad, high = o[2:7]
            a, low = np.radians(a), Z < foot + high + 35  # it hangs lower than the arm thinks
            if low.any():
                ox, oy = hands.around.there(q, o)
                along, beside = [np.linspace(v[low][None], v[low][:, None], 5) for v in ((X - ox) * np.cos(a) + (Y - oy) * np.sin(a), (Y - oy) * np.cos(a) - (X - ox) * np.sin(a))]
                if ((np.abs(along) < long / 2 + 5) & (np.abs(beside) < broad / 2 + 5)).any():
                    return f"what it holds would brush number {k} on the way there"


def over_it(p):  # how high the hand comes to a place where it puts something down
    return (110, p.z + 60, p.z + 45, p.z + 30, p.z + 20) if p.tilt > 60 else (p.z + 50, p.z + 30, p.z + 20)


def grip(n, z=None, tilt=0, roll=-90):
    "Takes number n the way you say, for what hold() and put() don't do: the fingertips close around its middle z mm over the desk (else half way up), with the hand tilted and turned like that. Just before, it looks from near where the thing is between the fingers, and puts itself right. So in your programs use this, not reach() and jaws(0). Returns how wide it is what it holds, and doesn't lift it."
    empty()
    t = numbered(n)
    size, high = (max(t["wide"], t["high"]), t["long"]) if t.get("stands") else (t["wide"], t["high"])
    z, wide, way = high / 2 if z is None else z, min(size + 20, 68), bearing(t["x"], t["y"])
    a, at = np.radians(tilt), np.array([t["x"], t["y"], z])
    back = np.array([*-np.sin(a) * np.array(pol(1, way, 0)[:2]), np.cos(a)])
    beside = np.array(pol((wide - size) / 2 - 4, way + roll, 0))  # the finger that stays still goes right beside it. Else the other one shoves it there, and what stands tips over
    jaws(wide)
    for far in (high - z + 25, high - z + 12) if tilt < 20 else (45, 30, 20):  # in line with the fingers. From there it sees all of it
        try:
            reach(*at + far * back, tilt, roll)
            break
        except Exception as no:
            why = no
    else:
        raise RuntimeError(f"the hand doesn't get before it like that: {why}")
    near = closer(t)
    off = np.array([near["x"] - t["x"], near["y"] - t["y"], 0])
    if np.hypot(*off[:2]) > 2:
        print(f"from near it is ({off[0]:.0f}, {off[1]:.0f}) mm beside where the list had it")
        t.update(x=near["x"], y=near["y"])
    reach(*at + off + beside + far * back, tilt, roll)
    feel(*at + off + beside, tilt, roll)
    read = jaws(0)
    if not read:
        reach(*at + off + far * back, tilt, roll)
        raise RuntimeError(f"the jaws missed number {n}")
    return read


def taken(n, t, s, deeper=0):  # takes it like that step says, and lifts it. deeper: mm, if it lies on something
    p, a = s.take, fingers(s.take)
    room = 10 if s.wide < 45 else 7
    wide = min(s.wide + 2 * room, 68)
    jaws(wide)
    at, thin = np.array([p.x, p.y]), t["high"] < 12 and not t.get("stands") and not t.get("foot")
    if p.tilt < 20:  # from above
        reach(*at, max(40, p.z + 40) if t.get("stands") or t.get("foot") else 40, p.tilt, p.roll)
        near = closer(t)
        at = at + (near["x"] - t["x"], near["y"] - t["y"]) + (6 * np.array(pol(1, bearing(*at) + p.roll, 0)[:2]) if t.get("foot") or t.get("stands") else 0)  # the finger that stays still right beside it, or the other one shoves it that far, and what is under it too
        reach(*at, 40 + t.get("foot", 0), p.tilt, p.roll)
        if thin:  # until it feels the desk: closed a few mm higher, the jaws squeeze a flat thing out from between them
            sink(0, p.tilt)
        else:
            feel(*at, p.z + (hands.sags(*at) - deeper) * bool(t.get("foot")), p.tilt, p.roll)
    else:
        for back in (55, 40, 28, None):  # in line with the fingers, or from right above it
            try:
                if back is None:
                    reach(*at, p.z + 60, p.tilt, p.roll)
                else:
                    q = np.r_[at, p.z] - back * a
                    if p.tilt > 60:
                        reach(*q[:2], max(q[2], 100), p.tilt, p.roll)
                    reach(*q, p.tilt, p.roll)
                break
            except Exception:
                if back is None:
                    raise
        feel(*at, p.z, p.tilt, p.roll)
    read = jaws(0)
    if not read or not -7 < read - s.wide < 5 + .3 * s.wide:  # the finger that moves swings: around something wide, its tip stands further out than the side that it touches
        if read:
            jaws(wide)
        reach(*at, p.z + 60, p.tilt, p.roll)
        raise RuntimeError(f"the jaws missed number {n}" if not read else f"the jaws read {read} mm there, and it should be {s.wide:.0f}")
    desk.held = [desk.things.pop(n) | dict(rel=90, off=(0, 0))]
    for up, part in ((90, 1), (70, 1), (50, 1), (60, .92), (30, 1)):
        try:
            reach(*at * part, p.z + up, p.tilt, p.roll)
            break
        except Exception as no:
            why = no
    else:
        raise RuntimeError(f"it can't lift it there: {why}")


def left(n, s, size, rod):  # puts down what it holds like that step says. Returns which side is up then
    p, a, t = s.put, fingers(s.put), desk.held[0]
    now = (2, 1) if rod and s.face[0] else s.face
    for q in s.via:
        reach(*q)
    if s.face[0] == 0 and p.tilt > 60:  # upright, by the level hand: that is what plumb() and leave() are for
        k = 1 if abs(s.wide - size[1]) < .1 else 2
        o = t | dict(wide=size[k], high=size[3 - k], grip=p.z)
        x, y = p.x, p.y
        for high in over_it(p):
            try:
                reach(x, y, high, 90)
                break
            except Exception as no:
                why = no
        else:
            raise why
        want = upright(o)
        low = sink(want + ABOVE * learnt("stand", o))
        if low > want + 25 + ABOVE:
            raise RuntimeError("something is there already: it came down on that")
        t["up"] = dict(name=t["name"], o=o, x=x, y=y, low=low, wide=s.wide, lean=0, n=n)
        if not learnt("stand", o):
            plumb()
        leave()
        if n in desk.things:
            desk.things[n] |= dict(x=s.x, y=s.y, top="up" if s.face[1] > 0 else "down")
        return now
    for high in over_it(p):
        try:
            reach(p.x, p.y, high, p.tilt, p.roll)
            break
        except Exception as no:
            why = no
    else:
        raise why
    on, foot = desk.under(s.x, s.y)
    high = p.z if on is None else p.z + hands.sags(p.x, p.y)
    feel(p.x, p.y, high + (0 if s.face[0] == 0 else 2), p.tilt, p.roll)
    if not hands.holding():
        desk.held = []
        raise RuntimeError("it has lost it on the way")
    jaws(min(s.wide + 12, 68))
    if on is not None or s.face[0] != min(range(3), key=lambda k: size[k]):  # it may slide off, or tip over. Only one finger opens, so first the middle between them goes over it again: that takes the other one off sideways
        reach(p.x, p.y, high, p.tilt, p.roll)
    for back, up in ((50, 0), (30, 0), (0, 50)):
        try:
            q = np.array([p.x, p.y, high]) - back * a
            reach(q[0], q[1], q[2] + up, p.tilt, p.roll)
            break
        except Exception:
            if up:
                raise
    o, desk.held = (desk.gone or [t])[0], []
    o = {k: v for k, v in o.items() if k not in HELD} | dict(x=s.x, y=s.y, turn=s.turn, beside=[], whole=True) | (dict(on=on, foot=foot) if on is not None else {})
    if s.face[0]:
        o |= dict(long=size[0], wide=size[3 - s.face[0]], high=size[s.face[0]])
        o.pop("stands", None), o.pop("top", None)
    else:
        o |= dict(long=size[0], wide=size[1], high=size[2], stands=True, top="up" if s.face[1] > 0 else "down")
    desk.things[n] = o
    return now


def hold(n, how="across"):
    "Takes number n off the desk and lifts it. how: 'across' its narrow side, or by its 'ends', which works when something lies along its side. hold([3, 4]) takes two that lie side by side at once."
    several = [*n] if isinstance(n, (list, tuple)) else [n]
    empty()
    things = closely(*several)
    if len(things) == 1 and things[0].get("foot"):  # off the top of something, where nothing stops the hand at the right height
        import plan
        for deeper in (0, 2, 4):
            t, = closely(several[0])
            try:
                taken(several[0], t, way_to(several[0], t, (t["long"], t["wide"], t["high"]), (2, 1), plan.FACES[:4], free(t["x"], t["y"], bearing(t["x"], t["y"])), None, False, 0, [])[0], deeper)
                return print(f"holds number {several[0]}")
            except RuntimeError as no:
                if "missed" not in str(no) or deeper == 4:
                    raise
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
        far = np.hypot(one["x"], one["y"])
        if far > 230 and (up := next((k for k, o in desk.things.items() if o.get("stands") and k not in several and np.hypot(o["x"] - one["x"], o["y"] - one["y"]) < 75), None)) is not None:
            raise No(f"{no}. Number {up} stands beside it. pull({several[0]}, {far - 45:.0f}) helps: it brings it nearer, clear of that", helps=lambda: pull(several[0], far - 45))
        beside = {k: apart for k, o in desk.things.items() if k not in several and not o.get("stands") and not o.get("open") and (apart := np.hypot(o["x"] - one["x"], o["y"] - one["y"])) < 70}
        if not beside or "get around" not in str(no):
            raise
        raise No(f"{no}. What lies beside it, number {min(beside, key=beside.get)}, has to go first", by=min(beside, key=beside.get))
    want = one["long"] if how == "ends" else one["wide"]
    if read <= want - 12 and len(things) > 1:  # it has lost the others
        several, things, one, want = several[:1], things[:1], things[0], things[0]["long" if how == "ends" else "wide"]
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
    "Lays what it holds down with its middle at (x, y), or as near to that as it gets without knocking over what stands there. turn: which way its long side points then, in deg from straight ahead towards the arm's left."
    from hands import Refused
    if not hands.holding():
        raise RuntimeError("it holds nothing")
    wide, rel, tall = hands.width(), desk.held[0]["rel"] if desk.held else 90, hands.standing()[0]
    a, b = np.mean([t["off"] for t in desk.held], axis=0) if desk.held else (0, 0)
    placed = lambda a, b, way: np.array([a * np.cos(way) - b * np.sin(way), a * np.sin(way) + b * np.cos(way)])

    def there(x, y):  # where the hand has to go for that, how its wrist and what it holds are turned then, and what it would knock over
        at = np.array([x, y], float)
        for _ in range(2):
            roll = min((turn - rel - bearing(*at) + 132) % 180 - 132, 46)
            way = np.radians(bearing(*at) + roll)
            at = (x, y) - placed(a, b, way)
        near = hands.apart([hands.pose(at, 5, 0, roll, wide)] * 2, min(wide + 12, 66), tall, None)[0] if tall else ()
        return at, roll, way, next((k for k, mm in zip(tall, near) if mm < 4), None)
    at, roll, way, by = there(x, y)
    if by is not None:  # mostly the cable of its camera, which hangs out further than the hand
        spots = [pol(r, w, 0)[:2] for r in range(150, 271, 20) for w in range(-60, 91, 10)]
        for x, y in sorted(spots, key=lambda p: np.hypot(p[0] - x, p[1] - y)):
            if all(np.hypot(x - t["x"], y - t["y"]) > 40 + max(t["long"], t["wide"]) / 2 for t in desk.things.values()):
                try:
                    at, roll, way, still = there(x, y)
                except Refused:
                    continue
                if still is None:
                    break
        else:
            raise No(f"there is no place where it could lay that down without knocking over number {by}", by=by)
        print(f"there it would knock over number {by}: it goes to ({x:.0f}, {y:.0f})")
    on, foot = desk.under(x, y)
    down = 5 if on is None else foot + hands.sags(*at)
    reach(*at, foot + 70, 0, roll)
    feel(*at, down, 0, roll)
    if not hands.holding():
        desk.held = []
        raise RuntimeError("it has lost it on the way")
    jaws(min(wide + 12, 66))
    if on is not None:  # only one finger opens, and the other one would drag it along
        reach(*at, down, 0, roll)
    reach(*at, foot + 90, 0, roll)
    now = []
    for t in desk.held:
        tx, ty = map(float, at + placed(*t["off"], way))
        now.append(desk.add({k: v for k, v in t.items() if k not in HELD} | dict(x=tx, y=ty, turn=float(np.degrees(way) + t["rel"]), beside=[]) | (dict(on=on, foot=foot) if on is not None else {})))
    desk.held = []
    print("let go of it" + f". It lies there as number {' and '.join(map(str, now))} now" * bool(now))


def free(x, y, way, keep=None):  # the nearest place to that one where the hand points straight down and nothing lies, and not in the strip that goes out from the base at way (deg), nor near keep
    good = [p for r in range(170, 251, 20) for w in range(-50, 81, 5) if abs((p := pol(r, w, 0)[:2])[1] * np.cos(np.radians(way)) - p[0] * np.sin(np.radians(way))) > 45
            and all(np.hypot(p[0] - t["x"], p[1] - t["y"]) > 45 + max(t["long"], t["wide"]) / 2 for t in desk.things.values())
            and (keep is None or np.hypot(p[0] - keep[0], p[1] - keep[1]) > 80)]
    if not good:
        raise RuntimeError("there is no free place to lay it down nearer to the arm")
    return min(good, key=lambda p: np.hypot(p[0] - x, p[1] - y))


def fingertips():
    "Where the two fingertips are now, (x, y, z) in mm, z over the desk: first the one that stays still, then the one that moves as the jaws open. That one swings on an arc, so wide open it is higher. To press or push with it, move the hand by as much as it is off."
    wait(0)  # until it is where reach() has sent it
    q, tip = hands.at(), hands.tip()
    ends = [tip, tip + hands.across(q, max(0, hands.width()))]
    return [(round(float(x)), round(float(y)), round(float(z - hands.high(x, y)))) for x, y, z in ends]


def rim_beyond(at, wide, high):  # whether the far rim of an open thing whose rim has its middle there is out of the hand's reach
    return hands.posed(pol(np.hypot(*at) + wide / 2 - 4, bearing(*at), 0)[:2], high + 40, 0, 0, 28) is None


def rim(cup):  # where the rim of that open thing of the list is, (x, y), by the wrist's camera from over it, and how high the hand is there
    at, known = np.array([cup["x"], cup["y"]]), sure(cup)
    for over in (135, 120, 105):
        try:
            reach(*at * (1 - (0 if known else 25) / np.hypot(*at)), over, roll=0)  # from there that camera sees all of it
            break
        except Exception:
            if over == 105:
                raise
    if known:
        return at, over
    at = ring(*at, cup["wide"], cup["high"])
    if at:
        cup["well"] = hands.clock.perf_counter()
    return at, over


def into(n):
    "Lets go of what it holds over the open thing number n, a cup for example."
    cup, wide = numbered(n), hands.width()
    if not hands.holding():
        raise RuntimeError("it holds nothing")
    at, over = rim(cup)
    cup["x"], cup["y"] = at = tuple(map(float, at)) if at is not None else (cup["x"], cup["y"])  # a finger or the cable may have pushed it since the last look
    reach(*at, cup["high"] + 14, roll=0)
    wait(0)
    if not hands.holding():
        desk.held = []
        raise RuntimeError("it has lost it on the way")
    jaws(min(wide + 22, 66))
    reach(*at, over, roll=0)
    cup["holds"], desk.held = cup.get("holds", 0) + len(desk.held), []
    print(f"let go over number {n}")


def aimed(x, y, tilt=90, lies=False):  # where the hand has to think that it is to be at that place of the list
    import plan
    return plan.aimed(x, y, tilt, lies, desk.astray())


def way_in(x, y, lean, wide, load=None):  # from how far beside it, seen from the base (deg), the level hand can swing in there with what it will hold. Found before it takes anything. load: see Hands.standing()
    from hands import Refused
    far, way, room = np.hypot(x, y), bearing(x, y), {}
    for off in (-15, 15, -10, 10, -5, 5, 0):
        try:
            over, beside, there = [hands.pose(np.array(pol(r, way + off * k, 0)[:2]), z, tilt, -90, wide) for r, k, z, tilt in ((200, 1, 130, 0), (far, 1, 110, 90 + lean), (far, 0, 110, 90 + lean))]
            rows = [over, *hands.path(over, beside), *hands.path(beside, there)]
        except Refused as no:
            why = no
            continue
        if not (things := hands.standing()[0]):
            return off
        near = hands.apart(rows, wide, things, load)
        room[off] = near.min()
        if room[off] > min(20, near[-1].min() - 2):  # they are up to 15 mm from where the list has them. At its place it may have to be nearer to one
            return off
    if not room or max(room.values()) < 0:
        raise RuntimeError(f"the level hand can't get in there from any side: {'it would knock something over' if room else why}")
    return max(room, key=room.get)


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
    swing = way_in(*aimed(x, y), lean, t["wide"], (t["wide"], t["long"], t["high"], min(0, t["long"] / 2 - 41.5)))
    by_cup = any(o.get("open") and np.hypot(o["x"] - t["x"], o["y"] - t["y"]) < o["wide"] / 2 + 50 for o in desk.things.values())  # a finger would come down on its rim
    out = np.array(pol(1, bearing(t["x"], t["y"]), 0)[:2])
    a = np.radians(t["turn"])
    grip = np.hypot(t["x"], t["y"]) + max(0, 41.5 - t["long"] / 2) * abs(out @ (np.cos(a), np.sin(a)))  # how far out the hand will take it, near its outer end
    if by_cup or t.get("foot") or hands.slant(grip * out, (x, y), t["wide"]) > 2:  # or from there it would stand askew, and fall. So first it goes elsewhere
        hold(n)
    for again in (False, True):
        if hands.held:
            lay(*free(t["x"], t["y"], bearing(x, y)), bearing(x, y))
            n = max(desk.things)
            t, = closely(n)
        up = missed = None
        try:
            up = stand_up(t["name"], t, aimed(x, y), swing=swing, lean=lean, stay=True, over=0 if lean or careful else ABOVE)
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
    n, x, y, stands, lay = up["n"], up["x"], up["y"], None, {*desk.things}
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
    if not stands and n in desk.things and not any(o["name"] == t["name"] and not o.get("stands") and k not in lay and np.hypot(o["x"] - x, o["y"] - y) < 80 for k, o in desk.things.items()):
        stands = True  # the desk isn't bare there, and none lies about: it only isn't known for what it is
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


def pull(n, to=285):
    "Pulls number n nearer to the arm, to about `to` mm from its base, with the closed fingertips behind its far side. For what lies more than 31 cm out, where hold() and stand() hardly get it. Nothing may lie right behind it or in its way. Looks at the end."
    empty()
    t, = closely(n)
    r, w = np.hypot(t["x"], t["y"]), bearing(t["x"], t["y"])
    half = reaches(t, w)
    far, end = r + half + 12, to + half + 6
    behind, ahead = (pol(far, w, 0)[:2], (18, 26), w), (pol((r + to) / 2, w, 0)[:2], (abs(r - to) + 2 * half, 2 * reaches(t, w + 90) + 6), w)
    for k, o in desk.things.items():
        for where, why in (behind, "right behind it, where the fingertips have to come down"), (ahead, "in its way"):
            if k != n and cv2.rotatedRectangleIntersection(where, ((o["x"], o["y"]), (o["wide"] + 8, o["high"] + 8) if o.get("stands") else (o["long"], o["wide"]), o["turn"]))[0]:
                raise No(f"number {k} lies {why}. So that one has to go first", by=k)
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
    thick = t["high"]  # what is pushed low, or not far enough, only slides
    push_over(*aimed(t["x"], t["y"], 40), high=max(40, .85 * t["long"]), back=toward_arm, on=max(14, .6 * thick + 6), beside=max(24, thick / 2 + 14), over=max(110, t["long"] + 15))
    for k in falls:  # the look says how they lie
        del desk.things[k]
    see(*pol(max(np.hypot(t["x"], t["y"]) - 40, 200), bearing(t["x"], t["y"]), 0)[:2])


def pour(n, x, y):
    "Takes the open thing number n by its far rim, empties it over the desk at about (x, y), straight ahead or on the arm's left, and stands it up again on bare desk at the arm's right. Looks at the end, so the list is right then."
    empty()
    t = numbered(n)
    at = pour_cup(t["name"], t["wide"], t["high"], deg=float(np.clip(bearing(x, y), -8, 42)), at=rim(t)[0], look=False)
    t |= dict(x=float(at[0]), y=float(at[1]))  # else the look goes by where it stood before
    see()
    if n not in desk.things or np.hypot(desk.things[n]["x"] - at[0], desk.things[n]["y"] - at[1]) > 60:
        raise No(f"the {t['name']} isn't where I stood it. The list is right now", helps=lambda: None)


def aside(n, keep=None):
    "Takes number n, which is in the way, to a free place nearer to the arm. keep: a place (x, y) that shall stay free. If something lies so close beside it that the jaws don't get around it either, it slides it along that until they do."
    t = numbered(n)
    try:
        hold(n)
    except No as no:
        if not no.by or numbered(no.by).get("on") == n:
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
    lay(*free(t["x"], t["y"], bearing(t["x"], t["y"]), keep), t["turn"])


def those(name, standing=False):
    "The numbers of all things of that name, or with that word in it, that lie on the desk, not in something open, by the list as it is at that moment, the nearest to the arm first. standing=True: of those that stand on their end."
    return sorted((k for k, t in desk.things.items() if name in (t["name"], *(t["name"] or "").split()) and bool(t.get("stands")) == standing and not t.get("inhand") and not any(
        o.get("open") and o is not t and np.hypot(o["x"] - t["x"], o["y"] - t["y"]) < .35 * o["wide"] for o in desk.things.values())), key=lambda k: np.hypot(desk.things[k]["x"], desk.things[k]["y"]))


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
    least, idle, first, last, stuck, more, never = len(which()), 0, [], [], set(), 0, []
    while now := [n for n in which() if not there(n, never)]:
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
            if n in desk.things and not -hands.kin.hi[0] < bearing(*place(n)) < -hands.kin.lo[0]:  # that won't change by what the others do
                print(f"until: number {n} lies further round than the base turns, so it is left out")
                never.append(place(n))
                continue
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
        left = len([n for n in which() if not there(n, never)])
        if left > len(now) and more < tries:  # some have come to light from under others, or have fallen over. That isn't its fault, but not for ever
            least, more = left + 1, more + 1
        if left < least:
            least, idle, first, last, stuck = left, 0, [], [], set()
        else:
            idle += .5 if helped else 1  # what helps may take a step of its own
        print(f"until: {left} still to do")
        if idle >= tries:
            raise RuntimeError(f"until: the last steps have brought nothing, and {left} are still to do")
