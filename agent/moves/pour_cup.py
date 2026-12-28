def pour_cup(cup="clear plastic cup", wide=91, high=77, deg=None, at=None, held=False, look=True):
    "Pours out what is in the nearest open cup, onto the desk at deg to the arm's left, by itself onto a bare place, and stands the empty cup up on the arm's right, with bare desk all round it, where nothing knocks against it and the hand still gets over its middle. Holds it by the far side of its rim, tips it toward the base and shakes it. Returns where it stands now, (x, y) mm. look=False: without a look whether it does."
    if not held:
        at = cup_at(cup, high) if at is None else np.array(at, float)
        if np.hypot(*at) > 268:  # its far rim is out of reach then
            pull_cup(*at, 255, high)
            at = cup_at(cup, high)
    if deg is None:
        x, y = mm(room(130, *pol(215, 10, 0)[:2]))
        deg = np.clip(np.degrees(np.arctan2(y, x)), -8, 42)  # further round, the cup knocks against what stands beside the desk's free part
    if held:
        g = high - 15
    else:
        g, a = hold_far_rim(at, wide, high), np.degrees(np.arctan2(at[1], at[0]))
        stroke([pol(245, float(w), high + 45) for w in np.linspace(a, deg, max(2, int(abs(deg - a) / 8)))], roll=0, speed=140)  # a full cup slipped out when it swung round fast
    pour_out(deg)
    spot, far, last = None, [], None
    for more in (110, 75, 40, 25, 10):  # the hand needs room beside it later. On a full desk a tighter place has to do
        for near in (-52, -40, -28):
            try:
                x, y = mm(room(wide + more, *pol(185, near, 0)[:2]))
                r, way = np.hypot(x, y) + wide / 2 - 4, np.degrees(np.arctan2(y, x))
                if r > 320:
                    raise RuntimeError("the only bare place for the cup is too far out to put things into it later")
                if way < -58:  # the base turns only to 65 deg on the right, so nothing could be dropped into it there
                    far.append((x, y, r, max(way, -62)))
                    continue
                reach(*pol(r, way, high + 45), roll=0)
                spot = x, y, r, way
                break
            except Exception as no:
                last = no
        if spot:
            break
    if not spot:  # better there than nowhere
        for x, y, r, way in far:
            try:
                reach(*pol(r, way, high + 45), roll=0)
                spot = x, y, r, way
                break
            except Exception as no:
                last = no
    if not spot:
        raise last
    x, y, r, way = spot
    print("the cup stands. That was", feel(*pol(r, way, g), roll=0), "mm early")
    jaws(22)
    reach(*pol(r, way, high + 50), roll=0)
    if look:
        stow()  # the hand hid the cup from the camera
        off = np.hypot(*(cup_at(cup, high) - (x, y)))
        if off > 60:
            raise RuntimeError(f"the cup isn't where I stood it, but {off:.0f} mm away: it slipped out of the jaws on the way")
    return x, y
