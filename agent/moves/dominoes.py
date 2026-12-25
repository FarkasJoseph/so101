def dominoes(name="domino", bearing=38):
    "Stands all the dominoes that lie on the desk up in one row, starts over when they fall, and knocks the first one over at the end. For 3 to 7 flat blocks about 5 cm long. The row needs an empty strip 28 to 40 cm from the arm's base, bearing degrees to its left."
    out = np.array([np.cos(np.radians(bearing)), np.sin(np.radians(bearing))])

    size = np.inf

    def lying():
        "Those that lie flat, or lean on each other along the row after a fall. One that stands looks tall, or longer than those: it hides the desk behind it."
        every = [o | dict(at=p, r=np.hypot(o["x"], o["y"])) for p in find(name) for o in [outline(name, at=p)]]
        return [o for o in every if o["high"] < o["long"] / 3 and o["long"] < 1.2 * size or abs((o["turn"] - bearing + 90) % 180 - 90) < 25]

    def stand(o, r):
        "Stands that one up, r mm from the arm's base. Returns whether it could."
        way = np.degrees(np.arctan2(o["y"], o["x"]))
        roll = (o["turn"] + 90 - way + 110) % 180 - 110
        if roll > 38:  # the wrist can't turn there: lay it down another way first
            move(name, "away from", o["at"], turn=way - 140, at=o["at"])
            return 0
        shut, ahead = [np.array([np.cos(a), np.sin(a)]) for a in np.radians([way + roll, way + roll + 90])]
        off = max(0, 40 - o["long"] / 2)  # near the end that points ahead, so that the level hand stays clear of the desk later
        middle, half = np.array([o["x"], o["y"]]) + off * ahead, o["wide"] / 2 * shut
        w = pick(pixel(*(middle - half), o["high"] / 2), pixel(*(middle + half), o["high"] / 2), o["high"])
        reach(*r * out, 110, 90)  # level: what pointed ahead points up now
        sink(o["long"] / 2 + off - 4)
        jaws(w + 16)
        reach(*r * out, 110, 90)
        return 1

    def topple(r):
        "Pushes what stands from r on over, away from the arm."
        jaws(0)
        reach(*(r - 60) * out, 90, 40)
        stroke([(*(r - 60) * out, 40), (*(r - 40) * out, 40), (*min(r + 12, 392) * out, 40)], tilt=40, speed=60)
        reach(*(r - 40) * out, 90, 40)
    if not (flat := lying()):
        raise RuntimeError(f"I can't see any {name} lying within reach")
    size, gap, stood, missed = np.median([o["long"] for o in flat]), 108 / max(4, len(flat) - 1), 0, 0
    while (flat := lying()) and missed < 3:
        fallen = [o for o in flat if o["r"] > 250 and abs(o["y"] * out[0] - o["x"] * out[1]) < 45]
        if fallen and stood:
            print("some fell: again from the start")
            topple(392 - gap * (stood - 1))
            stood = 0
            continue
        for o in sorted(fallen or flat, key=lambda o: o["r"] if fallen else abs(o["r"] - 220)):  # the nearest of the fallen ones lies on top
            try:
                if fallen:
                    move(name, "at", room(60, 190, -80), at=o["at"])
                else:
                    stood += stand(o, 392 - gap * stood)
                missed = 0
                break
            except Exception as no:
                print(no)
        else:
            print(f"I can't get at the rest. Please lay each {name} flat and nearer to me, with some room around it")
            changed(30)
            missed += 1
    if stood:
        topple(392 - gap * (stood - 1))
    print("stood up", stood, "and pushed the first one" * bool(stood))
