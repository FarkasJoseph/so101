def regrip(x, y, z, turn, to, z2, roll2):
    "Takes the top flat thing of a tower at (x, y) mm, fingertips z mm up, and lays it at `to`, fingertips z2 up."
    import numpy as np
    r = float(np.clip((turn - 90 - np.degrees(np.arctan2(y, x)) + 125) % 180 - 125, -109, 39))
    jaws(40)
    reach(x, y, 70, roll=r)
    feel(x, y, z, roll=r)
    w = jaws(0)
    reach(x, y, 100, roll=r)
    if w < 15: raise RuntimeError("I didn't get the top one")
    reach(*to, 100, roll=roll2)
    feel(*to, z2, roll=roll2)
    jaws(34)
    reach(*to, 115, roll=roll2)
