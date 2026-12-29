def put(n, to, up="same", turn=None):
    "Brings number n to where you want it, resting the way you want it. to: the place (x, y) for its middle, or the number of another thing: on top of that and of what lies there already, or into it if it is open. Something open, like a cup, goes there with all that is in it. up: which side of it is up then: 'same' as now, 'over' for the opposite one, 'flat' or 'edge' for lying on its broad or on its narrow side, 'end' for standing on whichever end, 'top' for standing on its foot, 'foot' for standing upside down. turn: which way its top end points then, in deg from straight ahead towards the arm's left, if that matters (or its other end, unless shape() has said which is which). It works out by itself how to take it, puts it down in between if one grip won't do, and lays aside what is in the way, three things at most. If there is no way it says so before it touches anything, and says what would work."
    import plan
    if up not in SIDES:
        raise ValueError(f"up is one of {', '.join(SIDES)}, not {up!r}")
    if hands.holding() and desk.held and n not in desk.things:  # it has that in its jaws already. Planned is only from the desk
        x, y, _ = hands.tip()
        lay(*free(x, y, bearing(x, y)))
        desk.things[n] = desk.things.pop(max(desk.things))
    empty()
    on = None if isinstance(to, (tuple, list)) else to
    t, = closely(n)
    if t.get("open"):
        if on is not None or up != "same":
            raise RuntimeError("what is open can only be brought to a place on the desk, upright, with all that is in it. pour() empties it")
        for tries in range(4):
            try:
                return carried(n, to)
            except No as no:
                if tries == 3 or no.by is None:
                    raise
                print(no)
                no.helps()
    size, now = (t["long"], t["wide"], t["high"]), (0, -1 if t.get("top") == "down" else 1) if t.get("stands") else (2, 1)
    rod, thin = bool(t.get("parts")) and all(p[0] == "round" for p in t["parts"]), sorted(range(3), key=lambda k: size[k])
    goal = {"same": [now], "over": [(now[0], -now[1])], "top": [(0, 1)], "foot": [(0, -1)], "end": [(0, 1), (0, -1)], "flat": [(thin[0], 1), (thin[0], -1)], "edge": [(thin[1], 1), (thin[1], -1)]}[up]
    if rod and now[0] and goal == [(now[0], -now[1])]:
        raise ValueError("something round has no other side to lie on")
    if rod:
        goal = [*{(2, 1) if f[0] else f for f in goal}]
    if on is not None and on in desk.below(n) and now in goal and turn is None:
        return print(f"number {n} lies on number {on} already")
    if on is None and now[0] and now in goal and not t.get("parts"):  # lying across others it has to be gripped above them, else the jaws only get its edge and drag the pile
        box = lambda o: ((float(o["x"]), float(o["y"])), (float(max(1, (o["long"] or o["wide"]) - 6)), float(max(1, o["wide"] - 6))), float(o["turn"] or 0))
        crosses = lambda o: not o.get("stands") and not o.get("open") and o.get("wide") and cv2.rotatedRectangleIntersection(box(t), box(o))[0] != 0
        others = {k for k in desk.things if k != n}
        if any(crosses(desk.things[k]) for k in others) and not any(n in desk.below(k) for k in others):
            try:
                k = unstack(n, (to[0], to[1]), t["turn"] if turn is None else turn)
                if k != n:
                    desk.things[n] = desk.things.pop(k)
                return print(f"number {n} is there now")
            except RuntimeError as no:
                if hands.holding():
                    raise
                print(f"put: {no}")
                t = found(n, t | dict(others=others))
    failed, helped, pulled, misses, most, via, vias, lower = [], 0, False, 0, 9, None, [], 0
    for tries in range(most):
        if on is not None and numbered(on).get("open"):
            if t.get("stands"):  # hold() is for what lies
                taken(n, t, way_to(n, t, size, now, plan.FACES[:4], free(t["x"], t["y"], bearing(t["x"], t["y"])), None, rod, 0, failed)[0])
            else:
                hold(n)
            return into(on)
        on = max((k for k in desk.things if k != n and on in desk.below(k)), key=lambda k: len(desk.below(k)), default=on)  # on top of what lies on that already
        x, y = via or ((numbered(on)["x"], numbered(on)["y"]) if on is not None else to)
        floor = 0 if on is None or via else top(numbered(on))
        if tries and now in goal and np.hypot(t["x"] - x, t["y"] - y) < (25 if rod and now[0] else 12) and (via or turn is None or now[0] == 0 or abs((t["turn"] - turn + 180) % 360 - 180) < 15 or not t.get("parts") and abs((t["turn"] - turn) % 360 - 180) < 15):
            if not via:
                return print(f"number {n} is there now")
            via = None
            continue
        try:
            steps = way_to(n, t, size, now, goal, (x, y), None if via else turn, rod, floor, failed, vias)
        except No as no:
            if via or no.via and len(vias) < 3:
                via = None if via else no.via
                if via:
                    vias.append(via)
                    print(f"it goes to ({via[0]:.0f}, {via[1]:.0f}) first")
                continue
            if (tries or no.by is not None) and np.hypot(t["x"], t["y"]) > 290 and not pulled:  # nearer in there are more ways to take it. And rather that than that the others have to move
                pulled = True
                with contextlib.suppress(Exception):
                    pull(n)
                    no = None
            while no:  # what stands against that may have something in its way itself
                helped += desk.things.get(no.by, {}).get("on") is None  # what lies on it has to go in any case
                if helped > 3 or not no.helps or tries and not no.by:
                    raise no
                print(f"{no}")
                try:
                    no.helps()
                    no = None
                except No as deeper:
                    no = deeper
            t, = closely(n)
            continue
        s, others = steps[0], {k for k in desk.things if k != n}
        if s.push:
            topple(n, s.push > 0)
            t, now = found(n, t | dict(x=s.x, y=s.y, others=others)), s.face
            t["turn"] = t["turn"] + 180 * (abs((t["turn"] - s.turn + 180) % 360 - 180) > 90)
            continue
        failed.append(s.take)
        done, was = False, now
        try:
            taken(n, t, s, lower)
            now = None
            now = left(n, s, size, rod)
            done = True
        except Exception as no:
            failed.append(s.put)
            if hands.holding():  # it can't let go of it there. So back to where it was
                with contextlib.suppress(Exception):
                    now = left(n, s._replace(put=s.take, face=was, x=t["x"], y=t["y"], turn=t["turn"], via=s.via[::-1]), size, rod)
            if tries == most - 1 or len(failed) > 10 or hands.holding():
                raise
            misses = misses + 1 if "the jaws missed" in str(no) else 0
            if misses and t.get("foot"):  # over the desk nobody knows to the mm how low the hand hangs: once more the same, only lower
                failed.remove(s.take)
                lower += 2
            if misses == 3:
                raise No(f"the jaws have closed on nothing three times where the list has number {n}, at ({t['x']:.0f}, {t['y']:.0f}). So it isn't quite there. See in the pictures where it is, and correct the list", helps=lambda: None)
            print(f"put: {no}")
        if done and len(steps) == 1 and not via and not (rod and now[0]):  # what is round may roll on
            return print(f"number {n} is there now")
        let = dict(desk.things.get(n) or t | dict(x=s.x, y=s.y))
        t = found(n, let | dict(others=others))
        if now is None or (now[0] == 0) != bool(t.get("stands")):  # which side is up can't be seen, but which way it has fallen
            now = (0, 1) if t.get("stands") else fallen(let, t, s, size)
        t["turn"] = t["turn"] + 180 * (abs((t["turn"] - s.turn + 180) % 360 - 180) > 90)  # a look can't tell its two ends apart
    raise No(f"number {n} still isn't there after {tries + 1} grips", helps=lambda: None)
