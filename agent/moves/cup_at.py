def cup_at(cup="clear plastic cup", high=72):
    "Where the foot of an open cup stands, (x, y) mm: the one nearest to the base."
    seen = [mm(p, high/2) for p in find(cup)]
    if not seen: raise RuntimeError("I see no " + cup)
    return min(seen, key=lambda p: np.hypot(*p))
