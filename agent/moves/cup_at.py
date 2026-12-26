def cup_at(cup="clear plastic cup", high=72):
    "Where the middle of an open cup stands, (x, y) mm: the one nearest to the base."
    seen = outlines(cup)
    if not seen: raise RuntimeError("I see no " + cup)
    # one is off toward the camera and the other away from it, because the desk's camera sees through the cup
    o = seen[0]; p = min((mm(q, high / 2) for q in find(cup)), key=lambda p: np.hypot(p[0] - o["x"], p[1] - o["y"]))
    return (np.array([o["x"], o["y"]]) + p) / 2
