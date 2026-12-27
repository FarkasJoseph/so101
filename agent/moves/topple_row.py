def topple_row(name="domino", most=5, way=None, swing=-1, knock=False):
    "Lines dominoes up, standing in a row. knock=True: and then knocks them all down in one go, like a chain. They may lie about anywhere: it finds up to five and a bare strip for the row by itself, stands the farthest up first, and tips that one towards the arm. What touches others or lies too far out it first lays on a free place, and what has fallen it takes out of the row again. way: deg to the arm's left for the row. swing: 1 to bring them in from the arm's left, -1 from its right."
    first, gap = 351, 18.5  # mm: the farthest place that a hand gets behind, and from one to the next. The nearest that a level hand gets is 276
    strip = {}

    def along(d, w):
        "How far out along the row, and how far beside it"
        c, s = np.cos(np.radians(w)), np.sin(np.radians(w))
        return d["x"] * c + d["y"] * s, d["y"] * c - d["x"] * s

    def sweep(views=(-24, 0, 24)):
        "All of them that the wrist's camera sees, each once, and where the desk is bare"
        every, seen = [], []
        for v in views:
            reach(*pol(225, v, 130))
            every += [d for d in outlines(name, wrist=True) if 120 < np.hypot(d["x"], d["y"]) < 420]
            here = [(w, r) for w in range(-24, 31, 3) for r in range(270, 411, 14) if abs(w - v) < 16]
            for p, ok in zip(here, bare([pol(r, w, 0)[:2] for w, r in here])):
                strip[p] = strip.get(p) or ok
        close = [dict(d, whole=True, fits=d["wide"] > 22, alone=True) for d in outlines(name) if np.hypot(d["x"], d["y"]) < 185]  # too near the base for that
        if hidden := [d for d in close if not d["fits"]]:  # by the arm itself, from the desk's camera
            reach(*pol(160, np.degrees(np.arctan2(hidden[0]["y"], hidden[0]["x"])), 130))
            every += [d for d in outlines(name, wrist=True) if np.hypot(d["x"], d["y"]) > 105]
        every += close
        for d in sorted(every, key=lambda d: (not d["whole"], not d["fits"])):
            if not near(d, seen):
                seen.append(d)
        return seen

    def near(d, those):
        return any(np.hypot(d["x"] - e["x"], d["y"] - e["y"]) < 20 for e in those)

    def in_row(d, wide=45):
        return abs(along(d, way)[1]) < wide and along(d, way)[0] > 255

    def on_edge(d):
        "It looks narrower then"
        return d["whole"] and d["wide"] < 23 and d["long"] - d["wide"] > 28 and not in_row(d)

    def standing(k):
        "How many of the first k stand: up to the nearest that does"
        reach(*pol(292, way, 130))
        up = stands_at([pol(first - i * gap, way, 0)[:2] for i in range(k)], name, dict(long=long, wide=wide)) if k else []
        return max((i + 1 for i, stands in enumerate(up) if stands), default=0)

    def beside(seen):
        "Other things that lie in the row's way, or so near to one of these that the jaws would take both"
        found, box = [], lambda o, more=0: ((o["x"], o["y"]), (o["long"] + more, o["wide"] + more), o["turn"])
        for b in (b for d in seen for b in d.get("beside", ())):
            if 42 < b["long"] < 85 and not near(b, found) and (in_row(b) or any(cv2.rotatedRectangleIntersection(box(b, 24), box(d))[0] for d in seen)):
                found.append(b)
        return found

    def aside(d, seen):
        lay_aside(d, [o for o in seen if o is not d], *pol(215, way - 30, 0)[:2])

    def clear(k):
        "Lays aside what has fallen in the row and what else lies there, and says how many of the first k stand"
        n = standing(k)
        for again in range(3):
            seen = sweep()
            bad = [f for f in [d for d in seen if in_row(d)] + beside(seen) if f["long"] > 45 and not (n and along(f, way)[0] > first - (n - .5) * gap)]
            for f in bad:
                try:
                    aside(f, seen)
                except Exception as no:
                    print(no)
            if not bad:
                break
        print(f"{n} stand")
        return n

    seen = sweep()
    flat = [d for d in seen if d["fits"]]
    if len(flat) < 2:
        raise RuntimeError(f"a row needs at least two that lie flat, and I see {len(flat)}")
    long, wide = [np.median([d[side] for d in flat]) for side in ("long", "wide")]
    if way is None:
        def blocked(w):  # what isn't bare there, but for the dominoes themselves: those go into the row first
            spots = [pol(r, w + s, 0)[:2] for s in (-3, 0, 3) for r in range(270, 411, 14) if strip.get((w + s, r)) is False]
            under = any(tall(*pol(r, w, 0)[:2]) > 40 for r in range(130, 300, 20))  # the wrist would lie on that
            return sum(all(np.hypot(x - d["x"], y - d["y"]) > 36 for d in seen) for x, y in spots) + 9 * under
        ways = {w: blocked(w) for w in range(-15, 25, 3)}
        good = [w for w in ways if ways[w] == min(ways.values()) < 3]
        if not good:
            raise RuntimeError("there is no bare strip 40 cm long ahead of the arm for the row")
        jaws(0)  # as they are for the push at the end: open, the hand is a bit further round
        for way in sorted(good, key=lambda w: abs(w) / 4 - min(abs(along(d, w)[1]) for d in flat)):
            try:
                for tilt in (50, 40):
                    reach(*pol(first + 24, way, 110), tilt)  # as far out as the push at the end begins
                break
            except Exception:  # something stands near there
                pass
        else:
            raise RuntimeError("the arm can't get behind any row that it could stand up here")
    flat = [d for d in flat if not on_edge(d)]
    k, falls, nearer, stuck = 0, 0, 0, []  # stuck: what it couldn't take, since it last took one. Another may set those free
    print(f"the row goes {way} deg to the arm's left")
    if beside(seen):
        clear(0)
        flat = []
    while True:
        if k < most and not flat:  # what others lay on can be had by now
            seen = sweep()
            flat = [d for d in seen if d["fits"] and not near(d, stuck) and not (k and in_row(d, 25) and along(d, way)[0] > first - (k - .5) * gap)]
            edge = [d for d in seen if on_edge(d) and not near(d, stuck)]
            if edge and len(flat) < most - k and falls < 9:
                falls += 1
                try:
                    tip_flat(edge[0])
                except Exception as no:
                    print(no)
                    stuck.append(edge[0])
                flat = []
                continue
        if k >= most or not flat or falls > 8:
            n = standing(k)  # one can fall as the hand leaves, and take the row with it
            if n >= k or falls > 8:
                k = n
                break
            print(f"only {n} of those {k} still stand")
            k, falls, flat = clear(k), falls + 1, []
            continue
        # first what lies in the way of the row, and then the farthest: the hand leans to get there, and can only make up for that at the row's far end. Those that touch
        # others get free as these are taken
        limit = 315 if k < 2 or nearer > 1 else 287
        d = min(flat, key=lambda d: (near(d, stuck), not d["alone"], not in_row(d, 60), np.hypot(d["x"], d["y"]) > limit, -np.hypot(d["x"], d["y"])))
        flat = [f for f in flat if f is not d]
        stands = None
        try:
            if d["alone"] and np.hypot(d["x"], d["y"]) < limit:
                stands = stand_up(name, d, pol(max(first - k * gap, 282), way, 0)[:2], swing=swing, gap=gap)
        except Exception as no:
            print(no)
            if "on its edge" in str(no):  # it has tipped it over
                falls, flat = falls + 1, []
                continue
            if wide := jaws(0):  # it still holds it, and mustn't let go of it in the row
                x, y = mm(room(70, *pol(215, way - 30, 0)[:2]))
                reach(x, y, 70)
                feel(x, y, 5)
                jaws(min(wide + 12, 66))
                reach(x, y, 90)
                falls, flat = falls + 1, []
                continue
        if stands:
            k, stuck, seen = k + stands, [], [s for s in seen if s is not d]
            print(f"{k} stand")
            continue
        falls += 1
        if falls > 8:
            print(f"{falls} times one fell over or couldn't be taken, so I leave it at those that stand")
            continue
        if stands is None:  # nothing has fallen: that one only has to lie elsewhere
            nearer += d["alone"]
            try:
                aside(d, seen)
                stuck, flat = [], []
            except Exception as no:
                print(no)
                if "get around" in str(no):
                    stuck.append(d)
            continue
        k, flat = clear(k), []
    if k < 2:
        raise RuntimeError(f"only {k} stand")
    if not knock:
        return
    snap(wrist=True)
    jaws(0)
    for again in (0, 1):
        push_over(*pol(first, way, 0)[:2], back=True, on=14)
        reach(*pol(225, way, 130))
        if bare([pol(first - (k - 1) * gap - 25, way, 0)[:2]])[0] is False:  # the last one has come down in front of its place
            up = 0
            break
        up = standing(k)
        print(f"{up} may still stand")
    snap(wrist=True)
    print(f"{k - up} of {k} went over")
    # far out it takes things badly, so it draws the whole line nearer. That also fells one that may still stand
    jaws(0)
    for tilt in (50, 60, 70):
        try:
            reach(*pol(first + 48, way, 70), tilt)
            stroke([pol(r, way, z) for r, z in ((first + 48, 70), (first + 48, 4), (first - 42, 4), (first - 42, 70))], tilt=tilt, speed=70)
            break
        except Exception as no:
            print(no)
