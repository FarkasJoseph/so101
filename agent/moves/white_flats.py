def white_flats(x=225, y=30, low=135, img=None):
    "All flat white things the size of a domino, dots or not, that the wrist's camera sees from over (x, y) mm, by their colour: dicts like outline()'s."
    import math
    if img is None:
        jaws(60)
        reach(x, y, 150)
        img = snap(wrist=True)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, low), (180, 60, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 4000:
            continue
        w = np.array([mm((float(px), float(py)), 8, wrist=True) for px, py in cv2.boxPoints(cv2.minAreaRect(c))])
        m, s, u = w.mean(axis=0), w[1] - w[0], w[2] - w[1]
        if np.hypot(*s) < np.hypot(*u):
            s, u = u, s
        l, b = float(np.hypot(*s)), float(np.hypot(*u))
        if 44 < l < 64 and 18 < b < 34:
            out.append(dict(x=float(m[0]), y=float(m[1]), long=l, wide=b, high=8, turn=math.degrees(math.atan2(s[1], s[0]))))
    return out
