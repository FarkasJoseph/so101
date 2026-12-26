def topple_row(name="domino", gap=26, way=None, swing=-1):
    "Stands up to five dominoes that lie about in a row that leads straight away from the arm, the farthest place first, and pushes the nearest one over so that all fall. Finds them and a bare strip in one sweep, takes in those of the row that stand already, and looks again only after one has fallen. way: deg to the arm's left for the row. swing: 1 to bring them in from the arm's left, -1 from its right."
    first = 357  # mm: the farthest place. At 380 the level hand stays too high to let go
    strip = {}

    def along(d, w):
        "How far out along the row, and how far beside it"
        c, s = np.cos(np.radians(w)), np.sin(np.radians(w))
        return d["x"] * c + d["y"] * s, d["y"] * c - d["x"] * s

    def sweep(views=(-24, 0, 24)):
        "All of them that the wrist's camera sees, each once, and where the desk is bare"
        jaws(40)
        every, seen = [], []
        for v in views:
            reach(*pol(225, v, 130))
            every += [d for d in outlines(name, wrist=True) if 120 < np.hypot(d["x"], d["y"]) < 415]
            here = [(w, r) for w in range(-24, 31, 3) for r in range(270, 411, 14) if abs(w - v) < 16]
            for p, ok in zip(here, bare([pol(r, w, 0)[:2] for w, r in here])):
                strip[p] = strip.get(p) or ok
        for d in sorted(every, key=lambda d: (not d["whole"], not d.get("fits", True))):
            if all(np.hypot(d["x"] - e["x"], d["y"] - e["y"]) > 20 for e in seen):
                seen.append(d)
        return seen

    def standing(seen):
        "Those that stand in the row, the farthest first. From above they look short"
        return sorted((d for d in seen if d["long"] < 45 and abs(along(d, way)[1]) < 25 and along(d, way)[0] > 260), key=lambda d: -along(d, way)[0])

    seen = sweep()
    flat = [d for d in seen if d.get("fits", True)]
    if way is None:
        def blocked(w):  # what isn't bare there, but for the dominoes themselves: those go into the row first
            spots = [(r * np.cos(np.radians(w + s)), r * np.sin(np.radians(w + s))) for s in (-3, 0, 3) for r in range(270, 411, 14) if (w + s, r) in strip and not strip[w + s, r]]
            return sum(all(np.hypot(x - d["x"], y - d["y"]) > 36 for d in seen) for x, y in spots)
        ways = {w: blocked(w) for w in range(-15, 25, 3)}
        good = [w for w in ways if ways[w] == 0] or [w for w in ways if ways[w] == min(ways.values()) < 3]
        if not good:
            raise RuntimeError("there is no bare strip 40 cm long ahead of the arm for the row")
        way = max(good, key=lambda w: min([abs(along(d, w)[1]) for d in flat] or [0]) - abs(w) / 4)
    k, falls = len(standing(seen)), 0
    count = min(5, k + len(flat))
    if count < 2:
        raise RuntimeError(f"a row needs at least two that I can get at, and I see {count}")
    gap = min(gap, 76 / (count - 1))  # nearer than 280 the level hand has no room
    print(f"a row of {count}, {way} deg to the arm's left" + f". {k} stand already" * bool(k))
    while k < count:
        far = first - k * gap
        if not flat:
            raise RuntimeError(f"I can't find another {name} for the row")
        # first what lies in the way of the row. Those that touch others get free as these are taken
        d = min(flat, key=lambda d: (not d["alone"], abs(along(d, way)[1]) > 60, np.hypot(d["x"], d["y"])))
        flat = [f for f in flat if f is not d]
        try:
            stands = stand_up(name, d, pol(far, way, 0)[:2], swing=swing)
        except RuntimeError as no:
            print(no)
            stands = False
        if stands:
            k += 1
            print(f"{k} of {count} stand")
            continue
        falls += 1
        if falls > 3:
            raise RuntimeError(f"{falls} times one fell over or couldn't be taken")
        seen = sweep()
        up = standing(seen)
        for i, f in enumerate(f for f in seen if f["long"] > 45 and abs(along(f, way)[1]) < 45 and along(f, way)[0] > 250):  # out of the row
            lift_flat(f, [o for o in seen if o is not f])
            reach(*pol(210, way - 28 - 18 * i, 60))
            sink(3)
            jaws(38)
            reach(*pol(210, way - 28 - 18 * i, 80))
        flat = [d for d in sweep() if d.get("fits", True)]
        k = len(up)
        print(f"{k} of {count} stand")
    near = pol(first - (count - 1) * gap, way, 0)[:2]
    jaws(0)
    reach(*pol(200, way, 130))
    snap(wrist=True)
    push_over(*near)
    reach(*pol(225, way, 130))
    ends = [along(d, way)[0] + d["long"] / 2 for d in outlines(name, wrist=True) if abs(along(d, way)[1]) < 45]
    snap(wrist=True)
    if not ends or max(ends) < 390:
        raise RuntimeError("the last one of the row doesn't seem to have fallen")
    print(f"all {count} went over, to the last one")
