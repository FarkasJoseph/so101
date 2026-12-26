def lay_narrow(x, y, turn, wide=26, z=9):
    "Lays the long thing it holds across its narrow way at (x, y) mm, long side at turn deg, and opens the jaws only to wide mm, so that they push nothing beside it."
    import math
    r = jaws_for(x, y, turn) - math.degrees(math.atan2(y, x))
    reach(x, y, 70, roll=r)
    sink(z)
    jaws(wide)
    reach(x, y, 40, roll=r)
    reach(x, y, 115, roll=r)
