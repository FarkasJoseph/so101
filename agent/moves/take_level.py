def take_level(x, y, n, turn, wide=42):
    "Takes the n-th domino from below off a tower at (x, y) mm, long side at turn deg."
    r = (turn - 90 - np.degrees(np.arctan2(y, x)) + 125) % 180 - 125
    r = float(np.clip(r, -109, 39))
    z = 8.5 * (n - 1) + 7
    jaws(wide)
    reach(x, y, 100, roll=r)
    left = feel(x, y, z, roll=r)
    if left > 4:
        reach(x, y, 100, roll=r)
        raise RuntimeError("a finger came down on the tower")
    w = jaws(0)
    reach(x, y, 105, roll=r)
    print(f"number {n} is {w:.0f} mm wide")
    if w < 15 or w > 32: raise RuntimeError("that isn't one domino across its narrow way")
