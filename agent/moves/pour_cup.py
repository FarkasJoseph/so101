def pour_cup(cup="clear plastic cup", wide=90, high=72, deg=None):
    "Pours out what is in the nearest open cup, onto the desk at deg to the arm's left, by itself onto a bare place, and stands the empty cup up on the arm's right, with bare desk all round it, where nothing knocks against it. Holds it by the far side of its rim, tips it toward the base and shakes it."
    if deg is None:
        x, y = mm(room(130, *pol(215, 10, 0)[:2]))
        deg = np.degrees(np.arctan2(y, x))
    g = hold_far_rim(cup_at(cup, high), wide, high)
    pour_out(deg)
    for more in (110, 75, 40, 25, 10):  # the hand needs room beside it later. On a full desk a tighter place has to do
        try:
            x, y = mm(room(wide + more, *pol(185, -52, 0)[:2]))
            r, way = np.hypot(x, y) + wide / 2 - 4, max(np.degrees(np.arctan2(y, x)), -62)
            if r > 320:
                raise RuntimeError("the only bare place for the cup is too far out to put things into it later")
            reach(*pol(r, way, high + 45), roll=0)
            break
        except Exception as no:
            if more == 10:
                raise
    print("the cup stands. That was", feel(*pol(r, way, g), roll=0), "mm early")
    jaws(22)
    reach(*pol(r, way, high + 50), roll=0)
    off = np.hypot(*(cup_at(cup, high) - (x, y)))
    if off > 60:
        raise RuntimeError(f"the cup isn't where I stood it, but {off:.0f} mm away: it slipped out of the jaws on the way")
