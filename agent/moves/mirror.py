def mirror(*names, minutes=5):
    "Copies what the person builds on the arm's left: lays the same things on its right, as in a mirror, and follows whenever they add, move or take away one. names: what they build with, like \"red brick\", \"blue brick\". There has to be a spare one for each on the arm's right."
    laid = {}  # {where it has laid one: the pixel it took that from}

    def near(p, places):
        "The nearest of those places, if that is within 2 cm."
        q = min(places, key=lambda q: np.hypot(*np.subtract(p, q)), default=None)
        return q if q is not None and np.hypot(*np.subtract(p, q)) < 20 else None

    def wrong(name):
        "The first thing of that name that isn't as the mirror wants it: (its pixel, where it should be, its direction there)."
        seen = {tuple(mm(p, 6)): p for p in find(name)}
        want = {(x, -y): p for (x, y), p in seen.items() if y > 10 and 0 < pixel(x, -y)[1] < 700}  # what the camera can see there
        mine = [at for at in seen if at[1] < -10]
        free = [at for at in mine if not near(at, want)]
        gone = [at for at in free if near(at, laid)]  # its copies of what isn't there any more
        for w in want:
            if free and not near(w, mine):
                one = (gone or free)[0]
                laid[w] = laid.pop(near(one, laid), seen[one])
                return seen[one], pixel(*w), -outline(name, at=want[w])["turn"]
        if gone:
            return seen[gone[0]], laid.pop(near(gone[0], laid)), None
    idle = missed = 0
    while idle < 30 * minutes:
        name, todo = next(((name, todo) for name in names if (todo := wrong(name))), (None, None))
        if todo and missed < 3:
            at, to, turn = todo
            try:
                take(name, at=at)
                put("at", tuple(to), turn=turn)
                missed = 0
            except Exception as no:  # what it still holds then, the next take() sees to
                print(no)
                missed += 1
        else:
            missed = 0 if changed(2) else missed
            idle += 1
