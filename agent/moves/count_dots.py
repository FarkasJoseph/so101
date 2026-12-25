def count_dots(d, img):
    "How many dots are on a flat domino. d: one of outlines(name, wrist=True), img: the snap(wrist=True) from the same place."
    def to_px(cx, cy, r):
        px = np.float32([(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)])
        return cv2.getPerspectiveTransform(np.float32([mm(tuple(map(float, p)), d["high"], wrist=True) for p in px]), px)
    H = to_px(800, 360, 200)
    for r in (90, 90):
        c = cv2.perspectiveTransform(np.float32([[(d["x"], d["y"])]]), H)[0, 0]
        H = to_px(float(c[0]), float(c[1]), r)
    a = np.radians(d["turn"])
    u, v = np.array([np.cos(a), np.sin(a)]) * (d["long"] / 2 - 1), np.array([-np.sin(a), np.cos(a)]) * (d["wide"] / 2 - 1)
    m = np.array([d["x"], d["y"]])
    corners = cv2.perspectiveTransform(np.float32([[m - u - v, m + u - v, m + u + v, m - u + v]]), H)[0]
    flat = cv2.warpPerspective(img, cv2.getPerspectiveTransform(corners, np.float32([(0, 0), (500, 0), (500, 240), (0, 240)])), (500, 240))
    flat = cv2.GaussianBlur(flat, (7, 7), 0).astype(float)
    far = np.linalg.norm(flat - np.median(flat.reshape(-1, 3), axis=0), axis=2)
    mask = cv2.morphologyEx((far > 45).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return sum(1 for x, y, w, h, area in stats[1:] if 25 < w < 90 and 25 < h < 90 and area > 500 and .5 < w / h < 2 and x > 1 and y > 1 and x + w < 499 and y + h < 239)
