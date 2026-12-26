def hold_far_rim(rim, wide=90, high=72):
    "Takes an open cup by the far side of its rim, one finger inside. rim: the middle of its rim, mm. Returns its grip: (mm from the base, height)."
    r = np.hypot(*rim) + wide/2 - 4; a = min(np.degrees(np.arctan2(rim[1], rim[0])), 40)
    jaws(28)
    reach(*pol(r, a, high + 40), roll=0)
    left = feel(*pol(r, a, high - 15), roll=0)
    if left > 5:
        reach(*pol(r, a, high + 40), roll=0)
        raise RuntimeError("a finger came down on something at the cup's far rim")
    jaws(0, thin=True)
    reach(*pol(r, a, high + 30), roll=0)
    return high - 15
