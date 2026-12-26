def white_ones(x, y):
    "Flat white things that the wrist's camera sees from over (x, y) mm: a list of (x, y, long, wide, turn)."
    import cv2, numpy as np
    reach(x, y, 125)
    img = snap(wrist=True)
    h = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = ((h[..., 1] < 60) & (h[..., 2] > 120)).astype(np.uint8)
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 4000: continue
        q = np.array([mm((float(u), float(v)), 8.5, wrist=True) for u, v in cv2.boxPoints(cv2.minAreaRect(c))], float)
        e, f = q[1] - q[0], q[2] - q[1]
        l, w = max(np.hypot(*e), np.hypot(*f)), min(np.hypot(*e), np.hypot(*f))
        g = e if np.hypot(*e) > np.hypot(*f) else f
        t = (np.degrees(np.arctan2(g[1], g[0])) + 90) % 180 - 90
        r = tuple(float(round(v, 1)) for v in (*q.mean(0), l, w, t))
        print("white shape: x %.0f, y %.0f, %.0f x %.0f mm, turned %.0f deg" % r)
        if 42 < l < 64 and 18 < w < 34: out.append(r)
    return out
