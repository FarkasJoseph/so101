def stack_flat(name="domino"):
    "Stacks all flat things of that name, like dominoes, into one tower on the one nearest to the base: finds them with the wrist's camera, feels on loose ones how thick they are, turns those on the spot that the jaws can't close across, and lets each one go flat and the same way round just over the top."
    def across(o):  # how the wrist has to turn to close across the narrow way of it, from -110 to 70 deg; it can't go beyond 40
        return (o["turn"] + 90 - np.degrees(np.arctan2(o["y"], o["x"])) + 110) % 180 - 110

    def apart(o, f):
        return np.hypot(o["x"] - f["x"], o["y"] - f["y"])

    def views():  # what the wrist's camera sees from each of three places
        for x, y in ((190, 60), (190, -60), (240, 0)):
            jaws(50)
            reach(x, y, 130)
            wait(1.5)
            yield [o for o in outlines(name, wrist=True) if o.get("whole", True)]

    def survey():  # all of them, the nearest to the base first
        found = []
        for o in sorted(sum(views(), []), key=lambda o: -o["long"]):  # half hidden ones are shorter: the longest look counts
            if all(apart(o, f) > 25 for f in found):
                found.append(o)
        return sorted(found, key=lambda o: np.hypot(o["x"], o["y"]))

    def closer(f, i):
        d = look_closer(name, f["x"], f["y"])
        if apart(d, f) > 25:
            raise RuntimeError(f"I lost sight of {name} number {i}")
        return d

    def turned(d, again):  # turns it on the spot if the wrist can't close across it, and looks again
        c = across(d)
        if -102 <= c <= 32:  # 8 deg to spare, as the look isn't exact
            return d
        swivel(d, (20 if c > 0 else -90) - c)
        jaws(50)
        return again()

    found = survey()
    if len(found) < 2:
        raise RuntimeError(f"I see {len(found)} {name}, too few for a tower")
    print(f"I see {len(found)} of them")

    # how thick they are is felt on loose ones: pressing on the tower would shove it aside
    felt = []
    for i in range(1, min(len(found), 4)):
        d = found[i] = closer(found[i], i + 1)
        jaws(0)
        reach(d["x"], d["y"], 45)
        left = feel(d["x"], d["y"], 0)
        reach(d["x"], d["y"], 45)
        jaws(50)
        if left > 0:
            felt.append(left)
    thick = np.median(felt) if felt else found[0]["high"]  # too thin to feel: then the guess has to do
    print(f"they are about {thick:.0f} mm thick")

    first = found[0]
    # the first is too near the base for a closer look
    b = turned(first, lambda: min(survey(), key=lambda o: apart(o, first)))
    bx, by = b["x"], b["y"]
    roll = min(max(across(b), -100), 30)
    high = 0  # of the tower so far
    for i, f in enumerate(found, 1):
        d = b if i == 1 else turned(closer(f, i), lambda: closer(f, i))
        # all are held across, never by the ends: the jaws hold a wide thing off centre compared with a narrow one
        a = np.radians(d["turn"] + 90)
        m, half = np.array([d["x"], d["y"]]), d["wide"] / 2 * np.array([np.cos(a), np.sin(a)])
        pick(pixel(*(m - half), d["high"] / 2), pixel(*(m + half), d["high"] / 2), d["high"])
        reach(bx, by, high + 45, roll=roll)
        gap = 0 if i == 1 else 2  # it falls the last 2 mm, so that it doesn't press on the tower
        low = high + 2 + gap  # the fingertips are 2 mm over what it is laid on
        left = feel(bx, by, low, roll=roll)  # the first too is taken and laid down, so that all lie alike
        if left > 0:  # the tower is higher than reckoned
            high += gap + left
            low += left + 2
            reach(bx, by, low, roll=roll)  # take the pressure off before the jaws open
        print(f"number {i}: let go with the fingertips {low:.0f} mm over the desk")
        drop()
        high += thick

    for seen in views():  # none may lie beside the tower
        for o in seen:
            if apart(o, b) > 40:
                # from afar the top of the tower itself is seen shifted outwards: from close behind it is much less so
                d = look_closer(name, o["x"], o["y"])
                if apart(d, b) > 40:
                    raise RuntimeError(f"a {name} still lies beside the tower, {d['x']:.0f} mm ahead, {d['y']:.0f} mm to the arm's left")
    print(f"all {len(found)} lie in one tower")