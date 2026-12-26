def pull_cup(x, y, to, high=72, wide=90):
    "Pulls an open cup that stands at (x, y) mm nearer, to `to` mm from the base, by the near side of its rim."
    a, r = np.arctan2(y, x), np.hypot(x, y)
    at = lambda r, z: (r*np.cos(a), r*np.sin(a), z)
    g = r - wide/2 + 3
    jaws(35)
    reach(*at(g, high + 45), roll=0)
    left = feel(*at(g, high - 20), roll=0)
    if left > 8:
        reach(*at(g, high + 45), roll=0)
        raise RuntimeError("a finger came down on the cup's rim")
    print("the jaws closed to", jaws(0), "mm on the rim")
    stroke([at(g, high - 18), at(g - (r - to), high - 18)], roll=0, speed=50)
    jaws(35)
    reach(*at(g - (r - to), high + 60), roll=0)
    return at(to, 0)[:2]
