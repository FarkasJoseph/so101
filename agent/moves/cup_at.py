def cup_at(cup="clear plastic cup", high=72):
    "Where the middle of an open cup's rim is, (x, y) mm: of the one nearest to the base. Its foot is below that, if it stands."
    for _ in range(4):  # clear plastic is overlooked now and then
        seen = outlines(cup)
        if seen: break
    if not seen: raise RuntimeError("I see no " + cup)
    s = seen[0]
    top, foot = np.array([s["top_x"], s["top_y"]], float), np.array([s["x"], s["y"]], float)
    near = top if np.hypot(*(top - foot)) < 50 else foot  # the top is sometimes seen far beside the cup
    return np.array(ring(*near, high=high) or near, float)
