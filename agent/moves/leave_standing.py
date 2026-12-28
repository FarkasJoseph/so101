def leave_standing(name, o, x, y, low, wide, lean=0, by_hand=False):
    "Lets go of what stand_up(stay=True) holds upright at (x, y), and backs off from it. Returns whether the camera at the side sees it stand."
    far, way = np.hypot(x, y), np.arctan2(y, x)
    by_itself = by_eye("stand", o) if not (lean or by_hand) else None
    if by_itself:
        raise RuntimeError(f"the {name} can't be set down upright there, so the jaws still hold it")
    thick = by_itself is None and o["high"] > 15
    if by_itself is None:
        if low > upright(o) + 8:  # held higher, for the small model to set it down
            low = sink(upright(o))
        jaws(wide + (8 if thick else 15))  # not more, for its neighbours in a row
    if thick:  # only one finger opens, and the tape on the other one still sticks to it. That comes off downwards, where the desk holds the thing: it can't tip over so far, between the fingers
        low = max(sink(low - 20), 36)
        jaws(min(wide + 25, 66))
        for nearer in range(round(o["high"]) + 6, -1, -6):  # beside it, and straight back until the fingertips are clear of it, or as far as the hand can get
            near = 1 - nearer / far
            try:
                stroke([(x, y, low), (x * near, y * near, low), (x * near, y * near, 110)], 90 + lean, speed=100)
                break
            except Exception:
                if nearer < 6:
                    raise
    back = max(far - 14, 275) / far
    for near, tilt in () if thick or by_itself is not None else ((back, 90 + lean), (1, 90 + lean), (back, 90)):  # straight back first, or the fingertips brush what stands behind it. If the hand can't get any nearer, straight up
        try:
            reach(x, y, low, tilt)  # the jaws' middle over it again: that takes the taped finger off sideways. Dragged back along it, that pulls its top over
            reach(x * near, y * near, low + 1, tilt)
            reach(x * near, y * near, 110, tilt)
            break
        except Exception as no:
            blocked = no
    else:
        if by_itself is None and not thick:
            raise blocked

    off = leans(o["wide"], o["high"], (x, y, o["long"]))
    return off is not None and abs(off) < 5
