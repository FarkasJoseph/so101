def lies_at(*corners):
    "Middle and long direction, in mm and deg, of a flat domino from its four corner pixels: two of one short end, then two of the other."
    c = [mm(p, 8) for p in corners]
    d = (c[2] + c[3] - c[0] - c[1]) / 2
    m = np.mean(c, axis=0)
    return float(m[0]), float(m[1]), float(np.degrees(np.arctan2(d[1], d[0])))
