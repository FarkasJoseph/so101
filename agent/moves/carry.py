def carry(x, y, close, z, x2, y2, close2, z2):
    "Takes a flat thing at fingertip height z and lays it at height z2, jaws closing along close and close2 deg."
    r = float(np.clip((close - np.degrees(np.arctan2(y, x)) + 125) % 180 - 125, -109, 39))
    jaws(42)
    reach(x, y, 95, roll=r)
    if feel(x, y, z, roll=r) > 4:
        reach(x, y, 110, roll=r)
        raise RuntimeError("a finger came down on something")
    jaws(0)
    reach(x, y, 95, roll=r)
    if not jaws(0): raise RuntimeError("nothing held")
    to_mm(x2, y2, z2, close2, 36, up=95)
