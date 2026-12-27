def leave_standing(name, o, x, y, low, wide, lean=0):
    "Lets go of what stand_up(stay=True) holds upright at (x, y), backs off from it, and looks whether it stands."
    far, way = np.hypot(x, y), np.arctan2(y, x)
    jaws(wide + 15)  # not more, for its neighbours in a row
    reach(x, y, low + 1, 90 + lean)
    back = max(far - 14, 275) / far
    if back < 1: reach(x * back, y * back, low + 1, 90 + lean)  # straight back first, or the fingertips brush what stands behind it
    reach(x * back, y * back, 110, 90 + lean)

    for r in (min(230, far - 75), min(far - 40, 290)):  # from right above, it wouldn't hide any of the desk
        reach(r * np.cos(way), r * np.sin(way), 130)
        stands, = stands_at([(x, y)], name, o)
        if stands:
            break
    print(f"the {name} " + ("stands" if stands else "has fallen over, or can't be seen to stand"))
    return stands
