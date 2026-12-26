def case_on_cup(cup, name="small box", low=62):
    "Takes the teal case gently across two flat sides and lowers it into the mouth of an open cup at cup=(x, y) mm, until it rests on what is in there."
    import numpy as np
    o = outline(name); k = look_closer(name, o["x"], o["y"])
    a = np.degrees(np.arctan2(k["y"], k["x"]))
    roll = min((r for r in [k["turn"] + 90*i - a for i in range(-4, 5)] if -108 <= r <= 38), key=lambda r: abs(r + 25))
    reach(k["x"], k["y"], 90, roll=roll); jaws(74)
    if feel(k["x"], k["y"], 14, roll=roll) > 3: raise RuntimeError("a finger came down on something beside the case")
    if jaws(0, gently=True) < 45: raise RuntimeError("I don't hold the case")
    reach(k["x"], k["y"], 105, roll=roll)
    reach(*cup, 108, roll=-90)
    left = feel(*cup, low, roll=-90)
    print("the case rests with the fingertips", round(low + left), "mm over the desk")
    snap(wrist=True); snap()
    jaws(66); reach(*cup, 109, roll=-90)
