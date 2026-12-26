def cup_at(cup="clear plastic cup", high=72):
    "Where the middle of an open cup's rim is, (x, y) mm: of the one nearest to the base. Its foot is below that, if it stands."
    seen = outlines(cup)
    if not seen: raise RuntimeError("I see no " + cup)
    return np.array([seen[0]["top_x"], seen[0]["top_y"]], float)
