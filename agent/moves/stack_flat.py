def stack_flat(name="domino"):
    "Stacks all flat things of that name, like dominoes, into one tower on the one nearest to the base: finds them with both cameras, confirms each by a closer look, feels how thick they are, drags those nearer that the open jaws can't get around, and lets each one go flat and the same way round just over the top."
    def polar(x, y):
        return np.hypot(x, y), np.degrees(np.arctan2(y, x))

    def wrist(o):  # how to turn the wrist to close across the narrow way of it
        c = (o["turn"] + 90 - polar(o["x"], o["y"])[1] + 110) % 180 - 110
        # pick() doesn't get to 30 to 75 deg: then the nearest it can, and the closing jaws straighten the thing
        return -104 if c > 52 else min(max(c, -104), 29)

    def apart(o, f):
        return np.hypot(o["x"] - f["x"], o["y"] - f["y"])

    def view(x, y, z):
        jaws(50)
        reach(x, y, z)
        wait(1.5)
        return outlines(name, wrist=True)

    def closer(o):  # how the one nearest to there really lies
        r, deg = polar(o["x"], o["y"])
        if r > 165:
            return look_closer(name, o["x"], o["y"])
        # there is no room behind it for look_closer(). Nearer to the base the arm can't get so high, nor further left with open jaws
        seen = view(*pol(135, min(deg, 29), 105))
        seen = [s for s in seen if s.get("whole", True)] or seen
        return min(seen, key=lambda s: apart(s, o)) if seen else o

    def survey(tower=None):  # all that don't lie in the tower, the nearest to the base first
        hints = list(outlines(name))
        for x, y, z in ((125, 45, 105), (125, -45, 105), (190, 60, 130), (190, -60, 130), (240, 0, 130)):
            hints += view(x, y, z)
        known = []
        # from afar places are off, and one thing can seem to be two: only what a closer look shows counts
        for h in sorted(hints, key=lambda o: -o["long"]):
            if any(apart(h, k) < 20 for k in known) or (tower and apart(h, tower) < 40):
                continue
            d = closer(h)
            if all(apart(d, k) > 15 for k in known) and not (tower and apart(d, tower) < 40):
                known.append(d)
        return sorted(known, key=lambda o: polar(o["x"], o["y"])[0])

    def within(d):  # drags it to where the open jaws fit around it, if they don't yet, and looks again
        r, deg = polar(d["x"], d["y"])
        a = np.radians(deg + wrist(d) + 180)  # from its middle to the finger that stays put, 35 mm off when they are open
        fr, fdeg = polar(d["x"] + 35 * np.cos(a), d["y"] + 35 * np.sin(a))
        far, left = r > 312 or fr > 328, fdeg > 41  # the arm gets 33 cm out, and its base turns 42 deg to the left
        if not (far or left):
            return d
        x, y, _ = pol(300 if far else r, deg + 38 - fdeg if left else deg, 0)
        drag(d, x, y)
        return closer(dict(d, x=x, y=y))

    found = survey()
    if len(found) < 2:
        raise RuntimeError(f"I see {len(found)} {name}, too few for a tower")
    print(f"I see {len(found)} of them")

    # how thick they are is felt on the nearest loose one: far out it reads too high, and on the tower it would shove that aside
    d = found[1]
    jaws(0)
    k = min(1, 280 / polar(d["x"], d["y"])[0])  # far out the arm can't get high: it comes from nearer to the base
    reach(d["x"] * k, d["y"] * k, 60)
    reach(d["x"], d["y"], 40)
    thick = sink(0)
    reach(d["x"], d["y"], 40)
    if thick <= 3:  # too thin to feel: then the guess has to do
        thick = d["high"]
    print(f"they are about {thick:.0f} mm thick")

    high = 0  # of the tower so far
    for i, f in enumerate(found, 1):
        try:
            d = f if i == 1 else closer(f)  # feeling may have shoved it a little
        except RuntimeError:  # the wrist's camera misses a blank white one now and then: then as the survey saw it
            d = f
        if apart(d, f) > 25:
            raise RuntimeError(f"I lost sight of {name} number {i}")
        d = within(d)
        if i == 1:
            b, bx, by, roll = d, d["x"], d["y"], wrist(d)
        a = np.radians(wrist(d) + polar(d["x"], d["y"])[1])  # the line along which the jaws close
        m, half = np.array([d["x"], d["y"]]), d["wide"] / 2 * np.array([np.cos(a), np.sin(a)])
        pick(pixel(*(m - half), thick / 2), pixel(*(m + half), thick / 2), thick)
        reach(bx, by, high + 45, roll=roll)
        gap = 0 if i == 1 else 2  # it falls the last 2 mm, so that it doesn't press on the tower
        low = high + 2 + gap  # the fingertips are about 2 mm over its underside
        left = feel(bx, by, low, roll=roll)  # the first too is taken and laid down, so that all lie alike
        if left > 0:  # the tower is higher than reckoned
            high += gap + left
            low += left + 2
            reach(bx, by, low, roll=roll)  # take the pressure off before the jaws open
        print(f"number {i}: let go with the fingertips {low:.0f} mm over the desk")
        drop()
        high += thick

    beside = survey(tower=b)
    if beside:
        d = beside[0]
        raise RuntimeError(f"a {name} still lies beside the tower, {d['x']:.0f} mm ahead, {d['y']:.0f} mm to the arm's left")
    print(f"all {len(found)} lie in one tower")
