def stand(n, x, y, lean=0, careful=False):
    "Takes number n, which lies flat, and stands it up on its end at (x, y), its broad side to the arm. That works 285 to 370 mm out. The hand comes from the arm's side, so what stands there already has to be further out. If the jaws miss it, it looks from nearer and tries that again by itself. lean: how many deg the hand holds its top back towards the arm as it lets go, or away from it if that is below 0: for when it tips over then. careful=True: it ends there, still holding it, so that you can look whether it is upright and clear of the others. Then tilt() or let_go()."
    empty()
    t, = closely(n)
    if not t["name"]:
        raise RuntimeError(f"it doesn't know what that is. If you do, tell it with name({n}, ...)")
    for k, o in desk.things.items():
        if o.get("stands") and (apart := np.hypot(o["x"] - x, o["y"] - y)) < 15:
            if apart < 8:
                raise RuntimeError(f"number {k} stands at ({o['x']:.0f}, {o['y']:.0f}), so near to that place that it would be knocked over")
            x, y = o["x"] + (x - o["x"]) * 16 / apart, o["y"] + (y - o["y"]) * 16 / apart
            print(f"that is too near to number {k}, which stands at ({o['x']:.0f}, {o['y']:.0f}): it goes to ({x:.0f}, {y:.0f})")
    for k, o in desk.things.items():
        a, dx, dy = np.radians(o["turn"]), x - o["x"], y - o["y"]
        if k != n and not o.get("stands") and abs(dx * np.cos(a) + dy * np.sin(a)) < o["long"] / 2 + 8 and abs(dy * np.cos(a) - dx * np.sin(a)) < o["wide"] / 2 + 8:
            raise No(f"number {k} lies there: it would come down on that", by=k)
    way, up = np.array([x, y]) / np.hypot(x, y), [(o["x"], o["y"]) for k, o in desk.things.items() if k != n and o.get("stands")]
    for more in (0, 3, 6, 9):  # so near to the arm the hand can't be held level: then a bit further out
        at = (x, y) + more * way
        for high in (110, 42):  # can it get there, and also up again? Else it says so before it has taken anything
            q = hands.pose(aimed(*at), high, 90 + lean, -90, t["wide"] + 15)
        if (hangs := hands.kin.pitch(q) + lean) < LEANS and all(np.hypot(*(at - other)) > 13 for other in up):
            break
    else:
        raise RuntimeError(f"so near to the arm the hand can't be held level, and it would stand leaning by {hangs:.0f} deg: 285 mm out is the nearest")
    if more:
        x, y = at
        print(f"so near to the arm the hand can't be held level: it goes {more} mm further out")
    lying = {k: (o["x"], o["y"], hands.high(o["x"], o["y"]), o["turn"], o["long"], o["wide"], o["high"], False) for k, o in desk.things.items() if k != n and not o.get("stands") and not o.get("open")}
    if under := [k for k, near in zip(lying, hands.around.near(q, t["wide"] + 15, lying.values(), None)) if near < -2]:  # what it only brushes far behind doesn't hold its foot off the desk
        raise No(f"the level hand would come down on number {under[0]} there: that has to go elsewhere first", by=under[0])
    swing = way_in(*aimed(x, y), lean, t["wide"], (t["wide"], t["long"], t["high"], min(0, t["long"] / 2 - 41.5)))
    by_cup = any(o.get("open") and np.hypot(o["x"] - t["x"], o["y"] - t["y"]) < o["wide"] / 2 + 50 for o in desk.things.values())  # a finger would come down on its rim
    out = np.array(pol(1, bearing(t["x"], t["y"]), 0)[:2])
    a = np.radians(t["turn"])
    grip = np.hypot(t["x"], t["y"]) + max(0, 41.5 - t["long"] / 2) * abs(out @ (np.cos(a), np.sin(a)))  # how far out the hand will take it, near its outer end

    def place():  # where to lay it down in between
        w = bearing(x, y)
        try:
            return free(t["x"], t["y"], w)
        except Exception:  # none near where it lay: then anywhere in good reach, best in line with where it shall stand
            for r, off in sorted(((r, off) for r in (250, 235, 220) for off in range(-90, 91, 5)), key=lambda c: abs(c[1]) + abs(c[0] - 250) / 5):
                if not -55 <= w + off <= 90:
                    continue
                spot = [float(v) for v in pol(r, w + off, 0)[:2]]
                for k, o in desk.things.items():
                    more = 50 if o.get("stands") or o.get("open") else 0  # the hand needs room beside what is tall
                    mine = (spot, (float(t["long"] + 16 + more), float(t["wide"] + 50 + more)), float(w))
                    if k != n and cv2.rotatedRectangleIntersection(mine, ((float(o["x"]), float(o["y"])), (float(o["long"]), float(o["wide"])), float(o["turn"])))[0]:
                        break
                else:
                    return spot
            raise

    if by_cup or t.get("foot") or hands.slant(grip * out, (x, y), t["wide"]) > 2:  # or from there it would stand askew, and fall. So first it goes elsewhere
        hold(n)
    for again in (False, True):
        if hands.held:
            lay(*place(), bearing(x, y))
            n = max(desk.things)
            t, = closely(n)
        up = missed = None
        try:
            up = stand_up(t["name"], t, aimed(x, y), swing=swing, lean=lean, stay=True, over=0 if lean or careful else ABOVE)
        except Exception as no:
            if again or hands.held:
                raise
            missed = no
        finally:  # it may also be broken off on the way
            if hands.held:
                desk.held = [desk.things.pop(n) | dict(rel=90, off=(0, min(0, t["long"] / 2 - 41.5)), up=up and up | dict(n=n))]
        if missed:  # so near its end the hand can't take it there. By its middle it can be laid where that is easier
            print(f"{missed}. Takes it by its middle, and lays it elsewhere first")
            hold(n)
            continue
        if learnt("stand", t) and not (lean or careful):  # that sets it straight itself as it lets go, or keeps it
            try:
                return leave()
            except RuntimeError:
                if again or not hands.holding():
                    raise
                continue  # taken anew it hangs otherwise
        off = plumb()
        if off is None or abs(off) < LEANS:
            break
    if careful:
        return print("it stands on the desk there, and is still held")
    if off is not None and abs(off) >= LEANS:  # if that can't be told it lets go: all of the first eleven such stood, and the look afterwards is sure
        raise RuntimeError(f"it is still held upright there: its top leans {side(off)}, so it would fall over. Look at that, then tilt(), let_go() or lay()")
    leave()
