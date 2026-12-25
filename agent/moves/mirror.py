def mirror(*names, minutes=5):
    "Copies what the person builds on the arm's left: lays the same things on its right, as in a mirror, and follows whenever they add, move or take away one. names: what they build with, like \"red brick\", \"blue brick\". There has to be a spare one for each on the arm's right."
    came = {}  # {where it has laid one: where that came from}

    def near(p, places):
        "The nearest of those places, if that is within 2 cm."
        q = min(places, key=lambda q: np.hypot(*np.subtract(p, q)), default=None)
        return q if q is not None and np.hypot(*np.subtract(p, q)) < 20 else None

    def wrong(name):
        "What would put it right, the best first: which one to take, where to lay it, and its direction there."
        seen = {tuple(mm(p, 6)): p for p in find(name)}
        want = {(x, -y): p for (x, y), p in seen.items() if y > 10 and 0 < pixel(x, -y)[1] < 700}  # what the camera can see there
        mine = sorted([at for at in seen if at[1] < -10 and not near(at, want)], key=lambda at: not near(at, came))  # first its copies of what isn't there any more
        for to, theirs in want.items():
            if mine and not near(to, seen):
                turn = -outline(name, at=theirs)["turn"]
                yield from [(at, to, way) for at in mine for way in (turn, None)]  # the wrist can't turn everywhere: then only the place counts
        yield from [(at, came[near(at, came)], None) for at in mine if near(at, came)]  # back to where it came from

    left = 60 * minutes
    while left > 0:
        at = None
        for name, (at, to, turn) in ((name, todo) for name in names for todo in wrong(name)):
            try:
                take(name, at=tuple(pixel(*at, 6)))
                put("at", tuple(int(v) for v in pixel(*to)), turn=turn)
                origin = came.pop(near(at, came), at)
                if to != origin:
                    came[to] = origin
                break
            except Exception as no:
                print(no)
        else:
            changed(rest := 20 if at else 2)  # nothing to do, or nothing that works until somebody changes something
            left -= rest
