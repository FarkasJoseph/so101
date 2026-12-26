def lift_flat(thing, others=()):
    "Takes a flat thing where it lies, across its narrow way, as near its middle as its neighbours let both fingers down, and lifts it. thing: what outlines(name, wrist=True) says of it, others: the same of what lies near. Gets 11 to 38 cm out: from 32.5 on it leans, and only takes what points away from the base. Returns how wide it is."
    import cv2
    dirs = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    box = lambda o, more=0: ((float(o["x"]), float(o["y"])), (float(o["long"]) + more, float(o["wide"]) + more), float(o["turn"]))

    def grips():
        for along in (0, 8, -8, 16, -16):
            m = np.array([thing["x"], thing["y"]]) + along * dirs(thing["turn"])
            way, far = np.degrees(np.arctan2(m[1], m[0])), np.hypot(*m)
            for turn in (thing["turn"], thing["turn"] + 90) if thing["long"] - thing["wide"] < 6 else (thing["turn"],):
                if far < 324:
                    tilt, roll = 0, (turn + 90 - way + 132) % 180 - 132
                    roll = min(roll, 46)
                else:
                    tilt, roll = 50, -90
                    if abs((turn - way + 90) % 180 - 90) > 22:
                        continue
                if not (115 < far < 382 and -62 < way < 100):
                    continue
                for room in (12, 7, 4):
                    wide = thing["wide"] + 2 * room
                    across = way + 90 if tilt else way + roll
                    ends = [((m + s * (wide / 2 + 5) * dirs(across)).tolist(), (12, 18), across) for s in (-1, 1)]
                    if wide < 76 and not any(cv2.rotatedRectangleIntersection(e, box(o))[0] for e in ends for o in others):
                        yield m, tilt, roll, wide
    found = next(grips(), None)
    if not found:
        raise RuntimeError(f"the jaws don't get around what lies at ({thing['x']:.0f}, {thing['y']:.0f})")
    m, tilt, roll, wide = found
    jaws(wide)  # before it goes there: the place is that of the middle between the fingers
    reach(*m, 60, tilt, roll)
    sink(0 if thing["high"] < 12 else thing["high"] / 3)
    held = jaws(0, gently=thing.get("soft", False))
    if held < .8 * thing["wide"]:
        jaws(held + 10)
        reach(*m, 70, tilt, roll)
        raise RuntimeError(f"the jaws missed what lies at ({thing['x']:.0f}, {thing['y']:.0f})")
    reach(*m, 90, tilt, roll)
    return held
