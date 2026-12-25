def draw(lines, paper="piece of paper"):
    "Draws or writes on a sheet of paper on the desk, with a fat felt pen that the person puts into its hand. lines: what it should look like, as a list of lines, each a list of points (x, y), with the largest y at the top of the picture. It is made as large as fits on the sheet, so any unit will do. Nothing smaller than a tenth of the whole: the pen strays by 1 or 2 mm."
    def way(deg):
        return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])

    def hand(p):
        "Where the ends of the fingers are when the pen is there: it stands about 8 mm further in, and they lean."
        return p * (1 + 8 / np.hypot(*p))
    UP, LEAN = 40, 40  # mm from the pen's tip to the ends of the fingers, and how far the hand leans, so that the pen clears the palm
    sheet = max([outline(paper, at=p) for p in find(paper)], key=lambda o: o["long"], default=None) or outline(paper)  # the largest one
    here = np.array(mm(pixel(sheet["x"], sheet["y"], sheet["high"])))  # paper is flat, however thick it looks
    side = max(range(4), key=lambda k: way(sheet["turn"] + 90 * k) @ here)  # the one away from the arm is its top
    up, right = way(sheet["turn"] + 90 * side), way(sheet["turn"] + 90 * side - 90)
    high, wide = (sheet["long"], sheet["wide"]) if side % 2 == 0 else (sheet["wide"], sheet["long"])
    for a, b in ((-1, -1), (1, -1), (-1, 1), (1, 1)):  # the pen comes into its hand over a corner
        corner = hand(here + a * (wide / 2 - 12) * right + b * (high / 2 - 12) * up)
        try:
            reach(*corner, 90, LEAN)
            break
        except Exception:
            continue
    jaws(32)
    reach(*corner, UP, LEAN)
    print("Please stand the pen on the paper between its fingers, tip down, and hold it by its top until they shut")
    for _ in range(20):
        wait(3)
        if jaws(0):
            break
        jaws(32)
    else:
        raise RuntimeError("nobody gave it a pen")
    lines = [np.array(line, float) for line in lines]
    low, top = np.vstack(lines).min(0), np.vstack(lines).max(0)
    fits = min((wide - 40) / max(top[0] - low[0], 1e-6), (high - 40) / max(top[1] - low[1], 1e-6))
    for size in (1, .85, .7, .55):  # smaller, if the arm can't get everywhere
        path = [(*corner, UP + 10)]
        for line in lines:
            line = [hand(here + (p - (low + top) / 2) @ np.array([right, up]) * fits * size) for p in line]
            path += [(*line[0], UP + 8), *[(*p, UP - 2) for p in line], (*line[-1], UP + 8)]  # 2 mm into the paper: the arm gives like a spring
        try:
            stroke(path, LEAN, speed=20)
            end = "that is the drawing"
            break
        except Exception as no:
            end = no
    reach(*corner, UP + 3, LEAN)
    print("Please take the pen by its top: it lets go in five seconds")
    wait(5)
    jaws(32)
    print(end)
