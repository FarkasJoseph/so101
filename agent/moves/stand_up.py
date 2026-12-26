def stand_up(name, thing=None, to=None, swing=None):
    "Stands a long thing that lies on the desk, like a glue stick or a domino, up on its end: at a bare place that it looks for, or at to=(x, y) mm, 28 to 39 cm from the base: look_around() says where there is room. thing: how the one that is meant lies, by outlines() or look_closer(). If it can't be taken where it lies, this first turns it on the spot, or drags it away from what touches it, 16 deg further to the arm's right: keep that free. swing: 1 or -1 to come in from the arm's left or right, away from what stands there. Returns whether it stands."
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
        roll = (o["turn"] + 90 - way + 110) % 180 - 110  # so that the jaws close across it. What points along way + roll + 90 then will point up
        shut, ahead = [np.array([np.cos(a), np.sin(a)]) for a in np.radians([way + roll, way + roll + 90])]
        off = max(0, 41.5 - o["long"] / 2)  # beyond its middle: the level hand comes down on the desk itself when it holds something lower than that
        middle, half = np.array([o["x"], o["y"]]) + off * ahead, o["wide"] / 2 * shut
        try:
            if not o.get("alone", True):
                raise RuntimeError(f"another one touches the {name}, so it may lie aslant")
            if again < 2 and not -100 < roll < 30:  # pick() refuses what is close to the ends of its range
                raise RuntimeError(f"the wrist hardly turns that far for the {name}")
            wide = pick(pixel(*(middle - half), o["high"] / 2), pixel(*(middle + half), o["high"] / 2), o["high"])
            break
        except Exception as no:
            if again == 2:
                raise
            print(f"{no}. Moves it first")
            far, side = np.hypot(o["x"], o["y"]), np.radians(way)
            if "wrist" in str(no):  # dragging wouldn't help: it turns along with the arm
                swivel(look_closer(name, o["x"], o["y"]), -60)
            else:
                far, side = 255 - 50 * again, side - np.radians(16)
                drag(o, far * np.cos(side), far * np.sin(side))
            o = look_closer(name, far * np.cos(side), far * np.sin(side))
    x, y = to
    far, way = np.hypot(x, y), np.arctan2(y, x)
    side = np.arctan2(o["y"], o["x"]) - way
    side = np.clip(way + np.sign(swing or side or 1) * max(abs(side), np.radians(15)), np.radians(-90), np.radians(40))  # as far as its base turns
    if swing:
        reach(200 * np.cos(side), 200 * np.sin(side), 130)
    reach(far * np.cos(side), far * np.sin(side), 110, 90)  # level: what pointed ahead points up now. The hand swings out for that, so not over what stands there
    reach(x, y, 110, 90)
    low = sink(o["long"] / 2 + off - 4)
    jaws(wide + 16)
    x, y = (x, y) + 6 * np.array([-np.sin(way), np.cos(way)])  # the finger that stays still away from it, or it would drag it over
    reach(x, y, low + 1, 90)
    reach(x, y, 110, 90)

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
    return stands
