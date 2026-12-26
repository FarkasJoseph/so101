def stand_cup(g, away, wide=90, high=72):
    "Stands the cup it holds by the far rim on the desk, on the arm's right, as near as fits to the places `away`, in mm."
    fits = []
    for deg in range(-26, 1, 2):
        for r in range(150, 231, 10):
            p = pol(r, deg, 0)
            d = min(np.hypot(p[0]-q[0], p[1]-q[1]) for q in away)
            if d > 62: fits.append((d, r, deg))
    if not fits: raise RuntimeError("no free place for the cup beside the dominoes")
    d, r, deg = min(fits)
    r += wide/2 - 4
    reach(*pol(r, deg, high + 45), roll=0)
    print("standing the cup down stopped", feel(*pol(r, deg, g), roll=0), "mm early")
    jaws(22)
    reach(*pol(r, deg, high + 50), roll=0)
