def shift(x, y, close, wide, x2, y2, close2, z=7, soft=False):
    "Takes the flat thing at (x, y) mm, `wide` mm across, jaws closing along close deg, and lays it at (x2, y2), jaws along close2."
    r = (close - np.degrees(np.arctan2(y, x)) + 125) % 180 - 125
    r = float(np.clip(r, -109, 39))
    jaws(wide + 14)
    reach(x, y, 95, roll=r)
    if feel(x, y, z, roll=r) > 4:
        reach(x, y, 110, roll=r)
        raise RuntimeError(f"a finger came down on something at {x}, {y}")
    w = jaws(0, gently=soft)
    reach(x, y, 95, roll=r)
    if w < wide * 0.6: raise RuntimeError(f"nothing held at {x}, {y}")
    to_mm(x2, y2, z, close2, wide + 11, up=95)
