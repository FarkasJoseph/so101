def white(x, y, high=8):
    "The flat white thing nearest to (x, y) mm in the wrist's picture, by its brightness against the desk, as a dict. Also for blank dominoes in poor light, that look_closer() misses."
    import numpy as np, cv2
    reach(260, 70, 130)
    g = cv2.GaussianBlur(cv2.cvtColor(snap(wrist=True), cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g[:, :500] = 0
    out = []
    for low in (75, 90, 105, 120, 135, 150, 165):
        for k in cv2.findContours((g > low).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(k) < 6000: continue
            q = np.array([mm(tuple(map(float, p)), high, wrist=True) for p in cv2.boxPoints(cv2.minAreaRect(k))])
            a, b = q[1]-q[0], q[2]-q[1]
            if np.hypot(*a) < np.hypot(*b): a, b = b, a
            if 44 < np.hypot(*a) < 60 and 19 < np.hypot(*b) < 32:
                m = q.mean(0)
                out.append(dict(x=float(m[0]), y=float(m[1]), long=52, wide=25, high=high, turn=float(np.degrees(np.arctan2(a[1], a[0])))))
    if not out: raise RuntimeError("no white thing in the wrist's picture")
    return min(out, key=lambda p: np.hypot(p["x"]-x, p["y"]-y))
