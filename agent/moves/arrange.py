def arrange(places):
    "Lays flat things into a pattern, like letters or a face: places is [(name, x, y, turn), ...], where the middle of each goes, in mm, and the direction of its long side, in deg. Of several of one name it takes those that lie best for it. What lies where something is to go, it lays aside first. If some of it is out of reach, all of it moves over."
    import cv2
    from scipy.optimize import linear_sum_assignment
    n = len(places)
    kinds = {p[0] for p in places} | {"domino", "eraser"}  # also what the pattern doesn't use can be in the way

    def wrist(x, y, turn, low=-109, high=39):  # how to turn the wrist there to close across the narrow way, or as nearly as it can
        c = (turn + 90 - np.degrees(np.arctan2(y, x)) + 110) % 180 - 110
        return low if c > 90 + (low + high) / 2 else min(max(c, low), high)

    def off(o, x, y, turn):  # mm and deg from there
        return np.hypot(o["x"] - x, o["y"] - y), abs((o["turn"] - turn + 90) % 180 - 90)

    def wrong(things):
        return [i for i in range(n) if off(things[i], *places[i][1:])[0] > 8 or off(things[i], *places[i][1:])[1] > 9]

    def box(o, more=0):
        return (float(o["x"]), float(o["y"])), (float(o["long"] + more), float(o["wide"] + more)), float(o["turn"])

    def shared(a, b, more=0):  # how much of the desk both would cover, in mm2
        how, points = cv2.rotatedRectangleIntersection(box(a, more), box(b))
        return cv2.contourArea(cv2.convexHull(points)) if how and points is not None else 0

    def clash(a, b, more=0):
        return shared(a, b, more) > 0

    def along(x, y, roll):  # the way the jaws close there, from the finger that doesn't move to the other
        a = np.radians(roll) + np.arctan2(y, x)
        return np.array([np.cos(a), np.sin(a)])

    def fingers(o, roll, span, still, moving):  # the desk that the two fingers need beside it, that many mm outwards
        u = along(o["x"], o["y"], roll)
        return [dict(x=o["x"] + s * u[0] * (span + size) / 2, y=o["y"] + s * u[1] * (span + size) / 2,
                     long=size, wide=18, turn=np.degrees(np.arctan2(u[1], u[0]))) for s, size in ((-1, still), (1, moving))]

    def hand(o, still, moving):
        return fingers(o, wrist(o["x"], o["y"], o["turn"]), o["wide"], still, moving)

    def grip(o, others=()):  # how to turn the wrist, how far to open, how far from square that is, where to go down, and whether that can be done
        roll = wrist(o["x"], o["y"], o["turn"])
        skew = (roll + np.degrees(np.arctan2(o["y"], o["x"])) - o["turn"]) % 180 - 90
        a = np.radians(abs(skew))
        span = o["wide"] * np.cos(a) + o["long"] * np.sin(a)
        for still, moving in ((12, 12), (9, 9), (12, 4), (4, 12), (6, 6), (4, 4)):  # mm free beside it, as what lies there allows
            fits = not any(clash(f, k) for f in fingers(o, roll, span, still + 8, moving + 8) for k in others)
            if fits and span + still + moving <= 58:  # from 60 on one finger is too high up for flat things
                break
        wide = min(span + still + moving, 58)
        u = along(o["x"], o["y"], roll)
        m = np.array([o["x"], o["y"]]) + (moving - still) / 2 * u
        ends = m, m - wide / 2 * u
        return roll, wide, skew, m, fits and all(-29 < np.degrees(np.arctan2(y, x)) < 41 and 110 < np.hypot(x, y) < 325 for x, y in ends)

    def near(name, o):  # how it lies, by the wrist's camera
        if o.get("sure"):
            return o
        if np.hypot(o["x"], o["y"]) > 165:
            d = dict(look_closer(name, o["x"], o["y"]))
        elif np.degrees(np.arctan2(o["y"], o["x"])) < 38:
            jaws(5)
            reach(o["x"], o["y"], 100)
            d = dict(outline(name, at=pixel(o["x"], o["y"]), wrist=True))
        else:
            return o
        return dict(d if off(d, o["x"], o["y"], 0)[0] < 25 else o, sure=True)  # further off it is another one

    def cost(o, place):  # what lies there already stays, and what the hand can't take comes last
        mm_off = off(o, *place[1:])[0]
        return mm_off if mm_off < 15 else mm_off + 200 + 200 * (not grip(o)[-1])

    def look():  # names and things as they lie now: first the one for each place, then all others
        reach(150, -60, 130)
        names, goes, rest = [p[0] for p in places], [None] * n, []
        for name in kinds:
            all_ = outlines(name)
            mine = [i for i in range(n) if names[i] == name]
            if len(all_) < len(mine):
                raise RuntimeError(f"I see {len(all_)} {name}, and the pattern takes {len(mine)}")
            used = set()
            if mine:
                for i, k in zip(*linear_sum_assignment([[cost(o, places[i]) for o in all_] for i in mine])):
                    goes[mine[i]] = all_[k]
                    used.add(k)
            rest += [(name, o) for k, o in enumerate(all_) if k not in used]
        return names + [r[0] for r in rest], goes + [r[1] for r in rest]

    def clear(o, place, others):  # its place, or as little beside it as keeps clear of the others and leaves some room for the fingers
        spots = [dict(o, x=place[1] + a, y=place[2] + b) for a in range(-6, 7) for b in range(-6, 7) if np.hypot(a, b) <= 6]
        # squared, so that neighbours share it and none ends up far off
        return min(spots, key=lambda s: 10 * sum(shared(s, k, 4) for k in others) + off(s, *place[1:])[0] ** 2
                                        + sum(shared(f, k) for f in hand(s, 10, 10) for k in others) / 4)

    def fitting(there):  # the places, moved over if the arm doesn't get to all of them. Nothing has moved yet
        for i in range(n):
            for k in range(i):
                if shared(there[i], there[k]) > 60:
                    a = there[i]
                    raise RuntimeError(f"places {k + 1} and {i + 1} would lie on each other: a {places[i][0]} is {a['long']} x {a['wide']} mm. Nothing has moved")
        for a, b in sorted(((a, b) for a in range(-120, 121, 10) for b in range(-200, 201, 10)), key=lambda p: np.hypot(*p)):
            if all(grip(dict(t, x=t["x"] + a, y=t["y"] + b))[-1] for t in there):
                if a or b:
                    print(f"some of that is out of reach, so all of it goes {a} mm further out and {b} mm further to the arm's left")
                return [(name, x + a, y + b, turn) for name, x, y, turn in places]
        raise RuntimeError("that pattern is larger than the arm's reach. Nothing has moved")

    def path(o, x, y):  # the desk that it sweeps when it is pulled there
        way = np.degrees(np.arctan2(y - o["y"], x - o["x"]))
        a = np.radians(way - o["turn"])
        return dict(x=(o["x"] + x) / 2, y=(o["y"] + y) / 2, long=np.hypot(x - o["x"], y - o["y"]), turn=way,
                    wide=o["long"] * abs(np.sin(a)) + o["wide"] * abs(np.cos(a)) + 4)

    def spot(o, others, pull=False):  # the nearest free place for it where the hand gets at it. pull: with the least in the way there
        for room in (30, 18, 8):  # on a full desk a tighter one has to do
            spots = [s for s in (dict(o, x=x, y=y) for x in range(125, 300, 15) for y in range(-195, 121, 15))
                     if 165 < np.hypot(s["x"], s["y"]) < 300 and not any(clash(s, b, room) for b in others) and grip(s, others)[-1]]
            if spots:
                s = min(spots, key=lambda s: (pull and sum(clash(path(o, s["x"], s["y"]), b) for b in others), off(s, o["x"], o["y"], 0)[0]))
                return s["x"], s["y"]
        raise RuntimeError("there is no room to lay something aside")

    def lay(name, d, x, y, turn, others, there):  # returns whether it lies there now
        roll, wide, skew, m, _ = grip(d, others)
        jaws(wide)
        reach(*m, 45, roll=roll)
        low = max(sink(0), 3)  # right down to take it, but 3 mm up to let go: pressed on the desk the jaws can stick
        # is a finger on top of something? Closing would only shove that. Up to 9 mm the arm may just not have got lower
        under = fingers(dict(x=m[0], y=m[1]), roll, wide, 8, 8)
        high_up = low > 9 or low > 6.4 and any(clash(f, k, 6) for f in under for k in others)
        held = 0 if high_up else jaws(0)
        if held < d["wide"] / 2:  # nothing, or only an edge of it
            if held:
                jaws(held + 8)
            reach(*m, 60, roll=roll)
            print(f"missed the {name} that I saw at ({d['x']:.0f}, {d['y']:.0f}), turn {d['turn']:.0f}, {d['wide']:.0f} wide")
            return False
        reach(*(m + (held - wide) / 2 * along(*m, roll)), 60, roll=roll)  # straight up: one finger has stayed where it was

        def lower(x, y, turn):
            roll = wrist(x, y, turn + skew)
            p = np.array([x, y])
            reach(*p, 60, roll=roll)
            return p, roll, feel(*p, low, roll=roll)

        p, roll, left = lower(x, y, turn)
        # it also stops early if it hangs askew, so that counts only with something right beside it
        aside = left > 6 and any(clash(dict(d, x=x, y=y, turn=turn), o, 8) for o in others)
        if aside:
            print(f"the {name} came down on what lies beside ({x:.0f}, {y:.0f}): it goes aside")
            reach(*p, 60, roll=roll)
            x, y = spot(d, others + there)
            turn = d["turn"]
            p, roll, left = lower(x, y, turn)
        wide = held + 8  # only just, or the finger shoves what lies beside it
        jaws(wide)
        p = p + ((wide - held) / 2 - 2.5) * along(x, y, roll)  # the other finger 2.5 mm off it, or it comes up with that one
        reach(*p, low + left + 3, roll=roll)
        # did it only hang askew, or is something under it? Then the open fingers don't get down to the desk beside it
        stuck = left > 4 and sink(0) > 7
        reach(*p, 60, roll=roll)
        if stuck and not any(clash(f, k, 10) for f in hand(dict(d, x=x, y=y, turn=turn), 12, 20) for k in others):
            raise RuntimeError(f"the {name} lies on something at ({x:.0f}, {y:.0f})")
        return not aside and not stuck

    for again_ in range(7):
        names, things = look()
        if not again_:
            places = fitting([dict(o, x=x, y=y, turn=turn) for o, (_, x, y, turn) in zip(things, places)])
        for i in wrong(things):  # what looks wrong gets a closer look
            if off(things[i], *places[i][1:])[0] < 25:
                things[i] = near(names[i], things[i])
        if not wrong(things):  # and at the end everything
            things[:n] = [near(names[i], things[i]) for i in range(n)]
        todo = wrong(things)
        if not todo:
            print(f"all {n} lie as they should")
            return
        if again_ == 6:
            break
        there = [dict(o, x=x, y=y, turn=turn) for o, (_, x, y, turn) in zip(things, places)]
        for k in range(n):  # what lies right already stays, and the others go by how it really lies
            if k not in todo:
                if any(clash(there[i], things[k], 20) for i in todo):
                    things[k] = near(names[k], things[k])
                there[k] = things[k]
        for i in todo * 4:  # things of this size may need a little more room
            there[i] = clear(there[i], places[i], there[:i] + there[i + 1:])
        hands = [hand(t, 8, 18) for t in there]
        for _ in range(3 * n):  # all that is to do, without a new look as long as it goes well
            if not todo:
                break
            # what is in its own place already isn't in the way
            loose = todo + list(range(n, len(things)))
            blocks = {i: [k for k in loose if k != i and (clash(there[i], things[k], 12) or any(clash(f, things[k]) for f in hands[i]))]
                      for i in todo}
            # first what will be least in the way of the fingers later
            i = min(todo, key=lambda i: (len(blocks[i]), sum(shared(there[i], f) for j in todo if j != i for f in hands[j])))
            free = not blocks[i]
            if not free:  # what lies in its place goes aside first
                i = blocks[i][0]
            d = things[i] = near(names[i], things[i])
            others = [o for k, o in enumerate(things) if k != i]
            taken = others if free else others + there
            if free:
                x, y, turn = there[i]["x"], there[i]["y"], places[i][3]
            if free and off(d, *places[i][1:])[0] <= 8 and off(d, *places[i][1:])[1] > 9:  # only its turn is wrong
                swivel(d, (turn - d["turn"] + 90) % 180 - 90)
                x, y = d["x"], d["y"]
                todo.remove(i)
            elif not grip(d, others)[-1]:  # out of reach, or no room for the fingers beside it: a fingertip on top pulls it
                if free and off(d, x, y, turn)[1] <= 9 and not any(clash(path(d, x, y), o) for o in others):
                    todo.remove(i)
                else:
                    x, y = spot(d, taken, pull=True)
                turn = d["turn"]
                drag(d, x, y)
            else:
                if not free:
                    (x, y), turn = spot(d, taken), d["turn"]
                if not lay(names[i], d, x, y, turn, others, there):
                    break
                if free:
                    todo.remove(i)
            things[i] = dict(d, x=x, y=y, turn=turn, sure=False)
    raise RuntimeError("the pattern isn't right yet")
