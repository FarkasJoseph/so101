def grip_flat(name, x, y):
    "Takes the flat thing of that name nearest to (x, y) mm by the wrist's camera, across its narrow way, and lifts it."
    r = np.hypot(x, y); k = max(r - 50, 125) / r
    jaws(50)
    reach(x*k, y*k, 105 if r < 190 else 120)
    seen = outlines(name, wrist=True)
    if not seen: raise RuntimeError("the wrist's camera sees no " + name + " there")
    t = min(seen, key=lambda o: np.hypot(o["x"]-x, o["y"]-y))
    if np.hypot(t["x"]-x, t["y"]-y) > 40: raise RuntimeError("no " + name + " near that place")
    x, y = t["x"], t["y"]
    roll = (t["turn"] + 90 - np.degrees(np.arctan2(y, x)) + 125) % 180 - 125
    roll = float(np.clip(roll, -109, 39))
    reach(x, y, 60, roll=roll)
    if feel(x, y, 6, roll=roll) > 5:
        reach(x, y, 120, roll=roll)
        raise RuntimeError("a finger came down on something beside the " + name)
    w = jaws(0)
    reach(x, y, 115, roll=roll)
    if w < 8: raise RuntimeError("the jaws shut on nothing")
    return roll
