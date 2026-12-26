def swing_cup(to=-14, cup="clear plastic cup", high=72, wide=90):
    "Pulls an open cup that stands more than 30 deg to the arm's right, where the hand can't get over its middle, round to `to` deg to the arm's left (-14: on its right), by the left side of its rim, so that drop_in() gets at it."
    c = np.array(cup_at(cup, high))
    deg = np.degrees(np.arctan2(c[1], c[0]))
    n = np.radians(deg + 101)  # from the cup's middle to where it is held
    p = c + (wide/2 - 3) * np.array([np.cos(n), np.sin(n)])
    r, a = np.hypot(*p), np.degrees(np.arctan2(p[1], p[0]))
    roll = (np.degrees(n) - a + 109) % 180 - 109
    print(f"the cup stands {deg:.0f} deg to the arm's left, I hold its rim at {a:.0f} deg")
    jaws(35)
    reach(*pol(r, a, high + 45), roll=roll)
    if feel(*pol(r, a, high - 18), roll=roll) > 8:
        reach(*pol(r, a, high + 45), roll=roll)
        raise RuntimeError("a finger came down on the cup's rim")
    print("the jaws closed to", jaws(0, gently=True), "mm on the rim")
    k = np.linspace(0, 1, 6)
    out = max(200 - np.hypot(*c), 0)
    stroke([pol(r + out*t, a + (to - deg)*t, high - 18) for t in k], roll=roll, speed=50)
    jaws(35)
    reach(*pol(r + out, a + to - deg, high + 55), roll=roll)
