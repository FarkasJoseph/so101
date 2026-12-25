def stand_up(name, thing=None, to=None, swing=None):
    "Stands a long thing that lies on the desk, like a glue stick or a domino, up on its end: at an empty place, or at to=(x, y) mm, 28 to 39 cm from the base: look_around() says where there is room. thing: how the one that is meant lies, by outlines() or look_closer(). If it can't be taken where it lies, this drags it nearer first, 16 deg further to the arm's right: keep that free, and to= away from there. swing: 1 or -1 to come in from the arm's left or right, away from what stands there. Returns whether it stands."
    o = thing or outline(name)
    if o["high"] > o["long"]:
        return True
    for again in (0, 1, 2):
        way = np.degrees(np.arctan2(o["y"], o["x"]))
        roll = (o["turn"] + 90 - way + 110) % 180 - 110  # so that the jaws close across it. What points along way + roll + 90 then will point up
        shut, ahead = [np.array([np.cos(a), np.sin(a)]) for a in np.radians([way + roll, way + roll + 90])]
        off = max(0, 41.5 - o["long"] / 2)  # beyond its middle: the level hand comes down on the desk itself when it holds something lower than that
        middle, half = np.array([o["x"], o["y"]]) + off * ahead, o["wide"] / 2 * shut
        try:
            if roll > 38:
                raise RuntimeError(f"the wrist doesn't turn that far for the {name}")
            if not o.get("alone", True):
                raise RuntimeError(f"another one touches the {name}, so it may lie aslant")
            wide = pick(pixel(*(middle - half), o["high"] / 2), pixel(*(middle + half), o["high"] / 2), o["high"])
            break
        except Exception as no:
            if again == 2:
                raise
            print(f"{no}. Pulls it nearer first")
            far, side = 255 - 50 * again, np.radians(way - 16)  # further right the wrist has to turn less to the left
            drag(o, far * np.cos(side), far * np.sin(side))
            o = look_closer(name, far * np.cos(side), far * np.sin(side))
    x, y = to or mm(room(60, 285, 0))
    far, way = np.hypot(x, y), np.arctan2(y, x)
    side = np.arctan2(o["y"], o["x"]) - way
    side = way + np.sign(swing or side or 1) * max(abs(side), np.radians(15))
    if swing:
        reach(200 * np.cos(side), 200 * np.sin(side), 130)
    reach(far * np.cos(side), far * np.sin(side), 110, 90)  # level: what pointed ahead points up now. The hand swings out for that, so not over what stands there
    reach(x, y, 110, 90)
    low = sink(o["long"] / 2 + off - 4)
    jaws(wide + 16)
    x, y = (x, y) + 6 * np.array([-np.sin(way), np.cos(way)])  # the finger that stays still away from it, or it would drag it over
    reach(x, y, low + 1, 90)
    reach(x, y, 110, 90)
    reach((far - 60) * np.cos(way), (far - 60) * np.sin(way), 120, 60)

    def there(p):
        "Is its near side where this one should stand? What stands behind it doesn't count."
        lies, out = np.radians(p["turn"]) - way, np.hypot(p["x"], p["y"])
        near = out - (p["long"] * abs(np.cos(lies)) + p["wide"] * abs(np.sin(lies))) / 2
        return abs(near - far + o["high"] / 2) < 12 and abs(out * np.sin(np.arctan2(p["y"], p["x"]) - way)) < 25
    stands = any(there(p) and p["wide"] > 1.2 * o["wide"] for p in outlines(name, wrist=True))  # its top is nearer to the camera, so it looks wider
    if not stands:  # twisted, it looks narrow from there: from above one that stands looks shorter than one that lies
        reach(230 * np.cos(way), 230 * np.sin(way), 130)
        stands = any(p.get("whole", True) and p["long"] < .92 * o["long"] and np.hypot(p["x"] - far * np.cos(way), p["y"] - far * np.sin(way)) < 25 for p in outlines(name, wrist=True))
    print(f"the {name} " + ("stands" if stands else "has fallen over"))
    return stands
