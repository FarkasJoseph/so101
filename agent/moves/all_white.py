def all_white(n, x, y):
    "white_flats(), with the brightness limit at which it sees at least n of them."
    jaws(60)
    reach(x, y, 150)
    img = snap(wrist=True)
    best = []
    for low in (135, 150, 120, 165, 180):
        w = white_flats(x, y, low, img)
        if len(w) > len(best):
            best = w
        if len(best) >= n:
            break
    return best
