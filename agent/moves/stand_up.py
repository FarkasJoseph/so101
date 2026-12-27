def stand_up(name, thing=None, to=None, swing=None, gap=0):
    "Stands a long thing that lies on the desk, like a glue stick or a domino, up on its end: at a bare place that it looks for, or at to=(x, y) mm, 28 to 39 cm from the base: look_around() says where there is room. thing: how the one that is meant lies, by outlines() or look_closer(). swing: 1 or -1 to come in from the arm's left or right, away from what stands there. gap: only for topple_row(), how far to go on if one stands there already. Returns whether it stands."
    import numpy as np
    o = thing or outline(name)
    if o["high"] > o["long"]:
        return True
    if to is None:
        free = look_around()
        good = [w for w in free if abs(w) < 36 and all((free.get(w + s) or 0) >= 360 for s in (-6, -3, 0, 3, 6))]
        if not good:
            raise RuntimeError(f"there is no bare place for the {name}, 28 to 36 cm out")
        w = np.radians(max(good, key=lambda w: abs(w - np.degrees(np.arctan2(o["y"], o["x"]))) - abs(w) / 2))
        to = 330 * np.cos(w), 330 * np.sin(w)
    for again in (0, 1, 2):
        way = np.degrees(np.arctan2(o["y"], o["x"]))
        roll = min((o["turn"] + 90 - way + 130) % 180 - 130, 44)  # so that the jaws close across it. What points along way + roll + 90 then will point up
        shut, ahead = [np.array([np.cos(a), np.sin(a)]) for a in np.radians([way + roll, way + roll + 90])]
        off = max(0, 41.5 - o["long"] / 2)  # beyond its middle: the level hand comes down on the desk itself when it holds something lower than that
        middle, half = np.array([o["x"], o["y"]]) + off * ahead, o["wide"] / 2 * shut
        try:
            wide = pick(pixel(*(middle - half), o["high"] / 2), pixel(*(middle + half), o["high"] / 2), o["high"])
            break
        except Exception as no:
            if again == 2:
                raise
            print(f"{no}. Looks at it from nearer")
            o = look_closer(name, o["x"], o["y"])
    if gap and wide < .35 * o["long"]:  # by its thin sides. It would stand across the row
        reach(*middle, 70, 0, roll)
        feel(*middle, 12, 0, roll)
        jaws(40)
        reach(*middle, 70, 0, roll)
        tip_flat(o)
        raise RuntimeError(f"the {name} stood on its edge")
    x, y = to
    far, way = np.hypot(x, y), np.arctan2(y, x)
    side = np.arctan2(o["y"], o["x"]) - way
    side = way + np.sign(swing or side or 1) * (np.radians(15) if swing else max(abs(side), np.radians(15)))
    for other in (False, True):  # something may stand on that side, where the arm must not go
        try:
            if swing:
                reach(200 * np.cos(side), 200 * np.sin(side), 130)
            reach(far * np.cos(side), far * np.sin(side), 110, 90)  # level: what pointed ahead points up now. The hand swings out for that, so not over what stands there
            break
        except Exception:
            if other:
                raise
            side = 2 * way - side
    reach(x, y, 110, 90)
    want, place = o["long"] / 2 + off - 4, 1
    while (low := sink(want)) > want + 25:  # it came down on something. Held askew the fingers are up to 15 mm higher
        reach(x, y, 110, 90)
        far, place = far - gap, place + 1
        if not gap or far < 274:
            x, y = max(far, 280) * np.cos(side), max(far, 280) * np.sin(side)
            reach(x, y, 110, 90)
            sink(want)
            jaws(wide + 20)
            reach(x, y, 110, 90)
            raise RuntimeError(f"there is no room to stand the {name} up: something is there already")
        x, y = far * np.cos(way), far * np.sin(way)
        reach(x, y, 110, 90)
    jaws(wide + 15)  # not more, for its neighbours in a row
    reach(x, y, low + 1, 90)
    back = max(np.hypot(x, y) - 14, 275) / np.hypot(x, y)
    if back < 1: reach(x * back, y * back, low + 1, 90)  # straight back first, or the fingertips brush what stands behind it
    reach(x * back, y * back, 110, 90)

    def there(p):
        "Is its near side where this one should stand? What stands behind it doesn't count."
        lies, out = np.radians(p["turn"]) - way, np.hypot(p["x"], p["y"])
        near = out - (p["long"] * abs(np.cos(lies)) + p["wide"] * abs(np.sin(lies))) / 2
        return -o["wide"] < near - far < 9 and abs(out * np.sin(np.arctan2(p["y"], p["x"]) - way)) < 25

    def upright(p, tilt):
        "One that lies looks as long from everywhere. The top of one that stands is nearer to the camera: it looks wider, or stretched away from it, or short from above."
        if there(p) and (p["long"] > 1.2 * o["long"] or tilt and p["wide"] > 1.2 * o["wide"]):
            return True
        close = np.hypot(p["x"] - far * np.cos(way), p["y"] - far * np.sin(way)) < 25
        return not tilt and p.get("whole", True) and p["long"] < .92 * o["long"] and close
    stands = False
    for r, z, tilt in ((far - 60, 120, 60), (230, 130, 0), (min(far - 40, 290), 130, 0)):
        reach(r * np.cos(way), r * np.sin(way), z, tilt)
        stands = any(upright(p, tilt) for p in outlines(name, wrist=True))
        if stands:
            break
    print(f"the {name} " + ("stands" if stands else "has fallen over, or can't be seen to stand"))
    return place * stands
