def topple_row(name="domino", most=5, way=None, swing=-1):
    "Stands up to five dominoes that lie about in a row that leads straight away from the arm, the farthest place first, and pushes the nearest one over so that all fall. Finds them and a bare strip in one sweep, and looks again only after something went wrong. What touches others or lies too far out it first lays on a free place, and what has fallen it takes out of the row again. way: deg to the arm's left for the row. swing: 1 to bring them in from the arm's left, -1 from its right."
    first, gap = 347, 17.5  # mm: the farthest place, or the last one slides out of reach as it falls, and from one to the next. The nearest that a level hand gets is 276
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
        every += [dict(d, whole=True, fits=True, alone=True) for d in outlines(name) if np.hypot(d["x"], d["y"]) < 185]  # too near the base for that
        for d in sorted(every, key=lambda d: (not d["whole"], not d["fits"])):
            if all(np.hypot(d["x"] - e["x"], d["y"] - e["y"]) > 20 for e in seen):
                seen.append(d)
        return seen

    def in_row(d, wide=45):
        return abs(along(d, way)[1]) < wide and along(d, way)[0] > 255

    def standing():
        "How many stand in the row. From nearly over them they look short"
        reach(*pol(292, way, 130))
        return sum(d["long"] < 45 and in_row(d, 25) for d in outlines(name, wrist=True))

    def aside(d, seen):
        "Lays it on a free place near the arm"
        lift_flat(d, [o for o in seen if o is not d])
        x, y = mm(room(70, *pol(215, way - 30, 0)[:2]))
        reach(x, y, 70)
        feel(x, y, 5)
        jaws(38)
        reach(x, y, 90)

    seen = sweep()
    flat = [d for d in seen if d["fits"]]
    if len(flat) < 2:
        raise RuntimeError(f"a row needs at least two that lie flat, and I see {len(flat)}")
    if way is None:
        def blocked(w):  # what isn't bare there, but for the dominoes themselves: those go into the row first
            spots = [pol(r, w + s, 0)[:2] for s in (-3, 0, 3) for r in range(270, 411, 14) if strip.get((w + s, r)) is False]
            return sum(all(np.hypot(x - d["x"], y - d["y"]) > 36 for d in seen) for x, y in spots)
        ways = {w: blocked(w) for w in range(-15, 25, 3)}
        good = [w for w in ways if ways[w] == min(ways.values()) < 3]
        if not good:
            raise RuntimeError("there is no bare strip 40 cm long ahead of the arm for the row")
        way = max(good, key=lambda w: min(abs(along(d, w)[1]) for d in flat) - abs(w) / 4)
    k, falls = 0, 0
    print(f"the row goes {way} deg to the arm's left")
    while k < most:
        if not flat:  # what others lay on can be had by now
            seen = sweep()
            flat = [d for d in seen if d["fits"] and not (k and in_row(d, 25) and along(d, way)[0] > first - (k - .5) * gap)]
            if not flat:
                break
        # first what lies in the way of the row. Those that touch others get free as these are taken
        d = min(flat, key=lambda d: (not d["alone"], not in_row(d, 60), np.hypot(d["x"], d["y"])))
        flat = [f for f in flat if f is not d]
        stands = None
        try:
            if d["alone"] and np.hypot(d["x"], d["y"]) < 315:
                stands = stand_up(name, d, pol(first - k * gap, way, 0)[:2], swing=swing)
        except Exception as no:
            print(no)
        if stands:
            k += 1
            print(f"{k} stand")
            continue
        falls += 1
        if falls > 6:
            raise RuntimeError(f"{falls} times one fell over or couldn't be taken")
        if stands is None:  # nothing has fallen: that one only has to lie elsewhere
            bad = [d]
        else:
            k, bad = standing(), None
        for again in range(3):
            seen = sweep()
            if bad is None or again:
                bad = [f for f in seen if f["long"] > 45 and in_row(f) and not (k and along(f, way)[0] > first - (k - .5) * gap)]
            for f in bad:
                try:
                    aside(f, seen)
                except Exception as no:
                    print(no)
            if not bad or stands is None:
                break
        flat = []
        print(f"{k} stand")
    if k < 2:
        raise RuntimeError(f"only {k} stand")
    jaws(0)
    reach(*pol(200, way, 130))
    snap(wrist=True)
    push_over(*pol(first - (k - 1) * gap, way, 0)[:2])
    reach(*pol(225, way, 130))
    ends = [along(d, way)[0] + d["long"] / 2 for d in outlines(name, wrist=True) if abs(along(d, way)[1]) < 45]
    snap(wrist=True)
    if not ends or max(ends) < first + 33:
        raise RuntimeError("the last one of the row doesn't seem to have fallen")
    print(f"all {k} went over, to the last one")
