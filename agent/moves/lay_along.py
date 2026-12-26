def lay_along(x, y, turn, z=8):
    "Lays what it holds at (x, y) mm, its long side at turn deg, when the jaws hold it across its narrow way."
    r = (turn + 90 - np.degrees(np.arctan2(y, x)) + 110) % 180 - 110
    if r > 40: raise RuntimeError("the wrist can't turn that far at this place")
    reach(x, y, 70, roll=r)
    feel(x, y, z, roll=r)
    jaws(45)
    reach(x, y, 100, roll=r)
