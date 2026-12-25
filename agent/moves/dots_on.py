def dots_on(total, g, name="domino"):
    "Whether a domino with that many dots, give or take one, lies on g, the outline() of a flat thing. By the wrist's camera, from nearer the base and further left, so that no finger hides it."
    k = 1 - 45 / np.hypot(g["x"], g["y"])
    reach(g["x"] * k, g["y"] * k + 40, 115)
    wait(1.5)
    img = snap(wrist=True)
    for e in outlines(name, wrist=True):
        if np.hypot(e["x"] - g["x"], e["y"] - g["y"]) < 30:
            n = count_dots(e, img)
            print(f"{n} dots on the one that lies there")
            if abs(n - total) <= 1:  # on white paper its outline is less exact, and a dot at the rim can be missed
                return True
    return False
