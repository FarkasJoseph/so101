def hold(n, how="across", part=True):
    "Takes number n off the desk and lifts it. how: 'across' its narrow side, or by its 'ends', which works when something lies along its side. hold([3, 4]) takes two that lie side by side at once. If something lies so close beside it that the jaws don't get around it, it first slides it along that until they do."
    several = [*n] if isinstance(n, (list, tuple)) else [n]
    empty()
    things = closely(*several)
    if len(things) == 1 and things[0].get("foot"):  # off the top of something, where nothing stops the hand at the right height
        import plan
        for deeper in (0, 2, 4):
            t, = closely(several[0])
            try:
                taken(several[0], t, way_to(several[0], t, (t["long"], t["wide"], t["high"]), (2, 1), plan.FACES[:4], free(t["x"], t["y"], bearing(t["x"], t["y"])), None, False, 0, [])[0], deeper)
                return print(f"holds number {several[0]}")
            except RuntimeError as no:
                if "missed" not in str(no) or deeper == 4:
                    raise
    if things[0].get("stands"):  # from above, by the two narrow sides of its foot
        things, how = [things[0] | dict(long=things[0]["wide"], wide=things[0]["high"], high=things[0]["long"], stands=False)], "ends"
    (x, y), (a, b), turn = cv2.minAreaRect(np.concatenate([cv2.boxPoints(((t["x"], t["y"]), (t["long"], t["wide"]), t["turn"])) for t in things]).astype(np.float32))
    long, wide, turn = (a, b, turn) if abs((turn - things[0]["turn"] + 90) % 180 - 90) < 45 else (b, a, turn + 90)  # as they lie, so that the jaws close over all of them
    one = things[0] if len(things) == 1 else things[0] | dict(x=x, y=y, long=long, wide=wide, turn=turn, beside=[])
    if len(things) > 1 and wide > 66:
        raise RuntimeError(f"together they are {wide:.0f} mm wide, and the jaws only get around 66")
    try:
        read = lift_flat(one, [o | dict(turn=one["turn"]) if o.get("open") else o for k, o in desk.things.items() if k not in several], (how == "ends",))
    except RuntimeError as no:
        if np.hypot(one["x"], one["y"]) > 305:
            raise No(f"{no}. So far out pull({n}) helps: it brings it nearer first", helps=lambda: pull(n))
        if np.hypot(one["x"], one["y"]) < 130:
            raise No(f"{no}. So near to the base outwards({several[0]}) helps: it pushes it further out first", helps=lambda: outwards(several[0]))
        far = np.hypot(one["x"], one["y"])
        if far > 230 and (up := next((k for k, o in desk.things.items() if o.get("stands") and k not in several and np.hypot(o["x"] - one["x"], o["y"] - one["y"]) < 75), None)) is not None:
            raise No(f"{no}. Number {up} stands beside it. pull({several[0]}, {far - 45:.0f}) helps: it brings it nearer, clear of that", helps=lambda: pull(several[0], far - 45))
        beside = {k: apart for k, o in desk.things.items() if k not in several and not o.get("stands") and not o.get("open") and (apart := np.hypot(o["x"] - one["x"], o["y"] - one["y"])) < 70}
        if not beside or "get around" not in str(no):
            raise
        by = min(beside, key=beside.get)
        if part and len(several) == 1 and how == "across" and not desk.things[by].get("foot") and desk.things[by].get("on") != several[0]:
            t, o = numbered(several[0]), numbered(by)
            off = lambda way: (t["x"] - o["x"], t["y"] - o["y"]) @ np.array(pol(1, way, 0)[:2])  # how far its middle is from the other's, that way
            both = lambda way: reaches(t, way) + reaches(o, way)
            side = max((t["turn"], t["turn"] + 90), key=lambda way: both(way) - abs(off(way)))  # the one along which they lie
            for way in sorted((side, side + 180), key=off, reverse=True):
                dx, dy = pol(both(way) + 20 - off(way), way, 0)[:2]
                to = t["x"] + dx, t["y"] + dy
                if not 130 <= np.hypot(*to) <= 305 or any((s.get("stands") or s.get("open")) and np.hypot(s["x"] - to[0], s["y"] - to[1]) < (t["long"] + s["wide"]) / 2 + 15 for s in desk.things.values()):
                    continue  # there it couldn't be taken, or it would push over what stands
                try:
                    nudge(several[0], dx, dy)
                except RuntimeError as why:
                    print(why)
                    continue
                print(f"slid it along number {by} first, to get the jaws around it")
                return hold(several[0], how, False)
        raise No(f"{no}. What lies beside it, number {by}, has to go first", by=by)
    want = one["long"] if how == "ends" else one["wide"]
    if read <= want - 12 and len(things) > 1:  # it has lost the others
        several, things, one, want, desk.near = several[:1], things[:1], things[0], things[0]["long" if how == "ends" else "wide"], None
        print(f"only has one of them, and takes it for number {several[0]}. The others still lie on the desk")
    shut = np.radians(hands.held.turn)
    askew = ((0 if how == "ends" else 90) - one["turn"] + hands.held.turn + 90) % 180 - 90
    if abs(askew) < 12 or abs(read - want) > 5:
        askew = 0  # else the jaws have turned it as they closed, until its sides lay flat against them
    slid = (hands.grasp(hands.taken)[0][:2] - (one["x"], one["y"])) @ (-np.sin(shut), np.cos(shut))  # they may have hold of it beside its middle
    turned = lambda dx, dy: (dx * np.cos(shut) + dy * np.sin(shut), dy * np.cos(shut) - dx * np.sin(shut) - slid)
    desk.held = [desk.things[k] | dict(rel=t["turn"] - hands.held.turn + askew, off=turned(t["x"] - one["x"], t["y"] - one["y"])) for k, t in zip(several, things)]
    for k in several:
        del desk.things[k]
    desk.tries.append(dict(move="hold", name=one["name"], how=how, far=np.hypot(one["x"], one["y"]), wide=read, expected=want, beside_middle=slid, askew=askew))
    print(f"holds number {' and '.join(map(str, several))}, {read} mm wide between the jaws" + f". It should be {want:.0f} there, so it may be something else, or only a part of it" * (abs(read - want) > 5))
