def move_case(x, y, name="small box"):
    "Takes the teal case gently across two flat sides and sets it down with its middle at (x, y) mm."
    o = outline(name)
    c = look_closer(name, o["x"], o["y"])
    a = np.degrees(np.arctan2(c["y"], c["x"]))
    rolls = [c["turn"] + 90*k - a for k in range(-4, 5)]
    roll = min((r for r in rolls if -108 <= r <= 38), key=lambda r: abs(r + 25))
    reach(c["x"], c["y"], 90, roll=roll)
    jaws(74)
    left = feel(c["x"], c["y"], 12, roll=roll)
    if left > 3:
        reach(c["x"], c["y"], 90, roll=roll)
        raise RuntimeError("a finger came down on something beside the case")
    w = jaws(0, gently=True)
    print("the case is", w, "mm wide between the jaws")
    if w < 45: raise RuntimeError("I don't hold the case")
    reach(c["x"], c["y"], 70, roll=roll)
    reach(x, y, 70, roll=roll)
    feel(x, y, 13, roll=roll)
    jaws(74)
    reach(x, y, 100, roll=roll)
