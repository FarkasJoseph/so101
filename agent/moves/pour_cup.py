def pour_cup(name="domino", cup="clear plastic cup", wide=90, high=72, deg=-10):
    "Pours the things of that name out of the nearest open cup onto the desk at deg to the arm's left (-10: on its right), and stands the cup up beside them. Holds it by the far side of its rim, tips it toward the base and shakes it."
    import numpy as np
    o = outlines(cup)
    if not o: raise RuntimeError("I see no " + cup)
    g = hold_far_rim((o[0]["x"], o[0]["y"]), wide, high)
    pour_out(deg)
    reach(*pol(240, 38, 130), roll=0)
    out = [p for p in (mm(q) for q in find(name)) if p[1] < 60]
    if not out:
        raise RuntimeError("no " + name + " came out on the desk, and I still hold the cup")
    print(len(out), name, "lie on the desk now")
    stand_cup(g, out, wide, high)
    if not outlines(cup): raise RuntimeError("I don't see the cup standing there")
