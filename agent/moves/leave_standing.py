def leave_standing(name, o, x, y, low, wide, lean=0, by_hand=False):
    "Lets go of what stand_up(stay=True) holds upright at (x, y), backs off from it, and looks whether it stands."
    far, way = np.hypot(x, y), np.arctan2(y, x)
    by_itself = by_eye("stand", o) if not (lean or by_hand) else None
    if by_itself:
        raise RuntimeError(f"the {name} can't be set down upright there, so the jaws still hold it")
    if by_itself is None:
        jaws(wide + 15)  # not more, for its neighbours in a row
    for back in () if by_itself is not None else (max(far - 14, 275) / far, 1):  # straight back first, or the fingertips brush what stands behind it. If the hand can't get any nearer, straight up
        try:
            reach(x * back, y * back, low + 1, 90 + lean)
            reach(x * back, y * back, 110, 90 + lean)
            break
        except Exception:
            if back == 1:
                raise

    for r in (min(230, far - 75), min(far - 40, 290)):  # from right above, it wouldn't hide any of the desk
        reach(r * np.cos(way), r * np.sin(way), 130)
        off = leans(o["wide"], o["high"], (x, y, o["long"]))
        stands = off is not None and abs(off) < 3 or stands_at([(x, y)], name, o)[0]
        if stands:
            break
    print(f"the {name} " + ("stands" if stands else "has fallen over, or can't be seen to stand"))
    return stands
