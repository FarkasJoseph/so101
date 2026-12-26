def fill_cup(name="domino", cup="clear plastic cup", high=72, wide=90):
    "Pulls the nearest open cup to 20 cm from the base if it is further out, then drops all flat things of that name into it, also those that only the wrist's camera sees. high, wide: the cup's rim, mm."
    import numpy as np
    c = cup_at(cup, high)
    if np.hypot(*c) > 225: c = pull_cup(*c, 200, high, wide)
    def left():
        out = []
        for v in [(200, 60, 150), (230, -30, 130)]:
            reach(*v)
            out += [(o["x"], o["y"]) for o in outlines(name, wrist=True) if np.hypot(o["x"]-c[0], o["y"]-c[1]) > 75 and np.hypot(o["x"], o["y"]) < 330]
        return out
    for i in range(12):
        todo = left()
        if not todo:
            print("no", name, "within reach lies outside the cup any more,", i, "went in")
            return
        grip_flat(name, *min(todo, key=lambda p: np.hypot(*p)))
        drop_in(c, high)
    raise RuntimeError("there is still a " + name + " outside the cup")
