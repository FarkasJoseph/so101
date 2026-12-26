def topple_row(name="domino", gap=26, leave=(), done=0, way=None):
    "Stands up to four dominoes that lie about in a row that leads straight away from the arm, the farthest place first, and pushes the nearest one over so that all fall. Looks for a bare direction and for the dominoes itself. leave: [(x, y), ...] in mm of those that it can't get at, beside a box for example. way: deg to the arm's left for the row. done: how many of it stand already, to go on with it."
    if way is None:
        free = look_around()
        ways = [w for w in free if abs(w) <= 12 and all((free.get(w + s) or 0) >= 400 for s in (-3, 0, 3))]
        if not ways:
            raise RuntimeError("there is no bare strip 40 cm long ahead of the arm for the row")

    def along(d, w):
        "How far out along the row, and how far beside it"
        c, s = np.cos(w), np.sin(w)
        return d["x"] * c + d["y"] * s, d["y"] * c - d["x"] * s

    def scan():
        "All that the wrist's camera sees of them, each once"
        jaws(50)
        every, seen = [], []
        for y in (-90, 0, 90):
            reach(230, y, 130)
            every += [d for d in outlines(name, wrist=True) if 185 < np.hypot(d['x'], d['y']) < 415]  # what is further out may be something else
        for d in sorted(every, key=lambda d: not d.get("whole", True)):
            if all(np.hypot(d["x"] - e["x"], d["y"] - e["y"]) > 20 for e in seen) and all(np.hypot(d["x"] - x, d["y"] - y) > 25 for x, y in leave):
                seen.append(d)
        return seen

    lying = scan()
    if way is None:
        way = max(ways, key=lambda w: min([abs(along(d, np.radians(w))[1]) for d in lying] or [0]))
    way = np.radians(way)

    def loose(seen, k):
        "Those that don't stand in the row yet, when k do"
        return [d for d in seen if not (k and abs(along(d, way)[1]) < 30 and along(d, way)[0] > 360 - (k - .5) * gap)]
    lying = loose(lying, done)
    count = min(4, done + len(lying))
    if count < 2:
        raise RuntimeError(f"a row needs at least two that I can get at, and I see {count}")
    spot = [(360 - (count - 1) * gap) * f(way) for f in (np.cos, np.sin)]  # the nearest one, if all stand already
    for k in range(done, count):
        far = 360 - k * gap  # at 380 the level hand stays 53 mm up, too high to let go
        spot, clear = [(r * np.cos(way), r * np.sin(way)) for r in (far, 235)]
        if k > done:
            lying = loose(scan(), k)
        if not lying:
            raise RuntimeError(f"I can't find another {name} for the row")
        # first what lies in the way of the row, then those that have to be dragged, while the row is short
        d = min(lying, key=lambda d: (abs(along(d, way)[1]) > 60, d.get("alone", True) and np.hypot(d["x"], d["y"]) <= 380, np.hypot(d["x"], d["y"])))
        if not stand_up(name, d, spot, swing=1):
            seen = scan()
            print("after the fall:", seen)
            standing = [f for f in seen if f["long"] < 45 and abs(along(f, way)[1]) < 30 and along(f, way)[0] > far + gap / 2]
            flat = [f for f in seen if f["long"] > 45 and abs(along(f, way)[1]) < 45 and along(f, way)[0] < far]
            if len(standing) < k or not flat:
                raise RuntimeError(f"{name} number {k + 1} fell, and not back out of the row")
            print("it fell back. Once more")
            drag(flat[0], *clear)
            if not stand_up(name, look_closer(name, *clear), spot, swing=1):
                raise RuntimeError(f"{name} number {k + 1} of the row fell over twice")
        print(f"{k + 1} of {count} stand")
    jaws(50)
    reach(200, 0, 130)
    snap(wrist=True)
    push_over(*spot)
    ends = [along(d, way)[0] + d["long"] / 2 for d in scan() if abs(along(d, way)[1]) < 45]
    reach(200, 0, 130)
    snap(wrist=True)
    if not ends or max(ends) < 395:
        raise RuntimeError("the last one of the row doesn't seem to have fallen")
    print(f"all {count} went over, to the last one")
