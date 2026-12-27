def leave_standing(name, o, x, y, low, wide, lean=0, by_hand=False):
    "Lets go of what stand_up(stay=True) holds upright at (x, y), backs off from it, and looks whether it stands."
    far, way = np.hypot(x, y), np.arctan2(y, x)
    by_itself = by_eye("stand", o) if not (lean or by_hand) else None
    if by_itself:
        raise RuntimeError(f"the {name} can't be set down upright there, so the jaws still hold it")
    if by_itself is None:
        if low > upright(o) + 8:  # held higher, for the small model to set it down
            low = sink(upright(o))
        jaws(wide + 15)  # not more, for its neighbours in a row
    back = max(far - 14, 275) / far
    for near, tilt in () if by_itself is not None else ((back, 90 + lean), (1, 90 + lean), (back, 90)):  # straight back first, or the fingertips brush what stands behind it. If the hand can't get any nearer, straight up
        try:
            reach(x * near, y * near, low + 1, tilt)
            reach(x * near, y * near, 110, tilt)
            break
        except Exception as no:
            blocked = no
    else:
        if by_itself is None:
            raise blocked

    off = leans(o["wide"], o["high"], (x, y, o["long"]))
    stands = off is not None and abs(off) < 5  # the camera at the side sees that from here, too
    ahead, across = np.array([np.cos(way), np.sin(way)]), np.array([-np.sin(way), np.cos(way)])
    for r in () if stands else (min(230, far - 75), min(far - 40, 290)):  # from right above, it wouldn't hide any of the desk
        reach(r * np.cos(way), r * np.sin(way), 130)
        off = leans(o["wide"], o["high"], (x, y, o["long"]))
        seen = [b is False for b in bare([(far + d) * ahead + s * across for d in (-24, -16, 17, 25) for s in (-7, 0, 7)])]  # what covers the desk before its place, and behind it
        stands = sum(seen[:6]) < 4 and (all(seen[6:]) if off is None else abs(off) < 5)  # one that fell towards the arm lies before its place, and then the side camera may see the next one there
        if stands:
            break
    print(f"the {name} " + ("stands" if stands else "has fallen over, or can't be seen to stand"))
    return stands
