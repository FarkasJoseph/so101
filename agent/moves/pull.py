def pull(n, to=285):
    "Pulls number n nearer to the arm, to about `to` mm from its base, with the closed fingertips behind its far side. For what lies more than 31 cm out, where hold() and stand() hardly get it. Nothing may lie right behind it or in its way, except one low thing that itself lies too far out to be taken: that is pushed along in front of it, and ends nearer still. Looks at the end."
    empty()
    t, = closely(n)
    r, w = np.hypot(t["x"], t["y"]), bearing(t["x"], t["y"])
    half = reaches(t, w)
    far, end = r + half + 12, to + half + 6
    behind, ahead = (pol(far, w, 0)[:2], (18, 26), w), (pol((r + to) / 2, w, 0)[:2], (abs(r - to) + 2 * half, 2 * reaches(t, w + 90) + 6), w)
    on = np.array(pol(1, w, 0)[:2])

    def meets(where, o):
        return cv2.rotatedRectangleIntersection(where, ((o["x"], o["y"]), (o["wide"] + 8, o["high"] + 8) if o.get("stands") else (o["long"], o["wide"]), o["turn"]))[0]

    along = []
    for k, o in desk.things.items():
        if k == n:
            continue
        if meets(behind, o):
            raise No(f"number {k} lies right behind it, where the fingertips have to come down. So that one has to go first", by=k)
        if meets(ahead, o):
            low = not o.get("stands") and not o.get("open") and (o.get("high") or 10) <= 25
            if along or not low or r <= to or np.hypot(o["x"], o["y"]) < 300:  # nearer in, the hand can take that one away by itself
                raise No(f"number {k} lies in its way. So that one has to go first", by=k)
            along.append(k)
    for k in along:  # too far out to be taken first: it comes along in front, if there is room for it
        o = desk.things[k]
        mid = np.array([o["x"], o["y"]]) - on * (r - to) / 2
        lane = ((float(mid[0]), float(mid[1])), (float(r - to + 2 * reaches(o, w)), float(2 * reaches(o, w + 90) + 6)), float(w))
        for j, other in desk.things.items():
            if j not in (n, k) and meets(lane, other):
                raise No(f"number {k} lies in its way, and would be pushed against number {j}. So that one has to go first", by=j)
    jaws(0)
    if along:
        print(f"number {along[0]} lies in front of it, too far out to be taken first: it is pushed along")
    for tilt in range(10, 71, 6):
        try:
            reach(*pol(far, w, 45), tilt)
            reach(*pol(far, w, 12), tilt)
        except Exception as no:
            why = no
            continue
        try:  # reach() leans further by itself where it has to, stroke() doesn't: then it needs more tilt
            stroke([pol(q, w, z) for q, z in ((far, 12), (far, 4), (end, 4), (end, 45))], tilt=tilt, speed=40)
            break
        except Exception as no:
            if "can't get to" not in str(no):
                raise
            why = no
    else:
        raise RuntimeError(f"the fingertips don't get behind it: {why}")
    for k in along:
        o = desk.things[k]
        gap = max(0, float((np.array([t["x"], t["y"]]) - (o["x"], o["y"])) @ on) - half - reaches(o, w))
        x, y = np.array([o["x"], o["y"]]) - on * max(0, r - to - gap)
        o.update(x=float(x), y=float(y), beside=[])
    t.update(x=float(to * np.cos(np.radians(w))), y=float(to * np.sin(np.radians(w))), beside=[])
    see(t["x"], t["y"])
