def lift_flat(thing, others=(), across_long=(False, True)):
    "Takes a flat thing where it lies, across its narrow way, as near its middle as its neighbours let both fingers down, and lifts it. thing: what outlines(name, wrist=True) says of it, others: the same of what lies near, of its kind. Gets 11 to 42 cm out: from 32.5 on it leans, and only takes what points away from the base. Returns how wide it is."
    import cv2
    others = [*others, *thing.get("beside", ())]
    dirs = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    box = lambda o, more=0: ((float(o["x"]), float(o["y"])), (float(o["long"]) + more, float(o["wide"]) + more), float(o["turn"]))

    def beside(m, tilt, roll, wide, spare):  # would the hand be that near to what stands?
        with contextlib.suppress(Exception):  # where it can't get to at all shows below
            return hands.beside(hands.pose(m, 4, tilt, roll, wide), wide, spare) is not None

    def grips(spare):
        for wide_way in across_long:  # across its long side only if its neighbours leave nothing else
            size, other, turn = (thing["long"], thing["wide"], thing["turn"] + 90) if wide_way else (thing["wide"], thing["long"], thing["turn"])
            for along in (0, 8, -8) if wide_way else (0, 8, -8, 16, -16):
                if along and other / 2 - abs(along) < 14:
                    continue  # pushed so near its end it turns as the jaws close, and slips out
                m = np.array([thing["x"], thing["y"]]) + along * dirs(turn)
                way, far = np.degrees(np.arctan2(m[1], m[0])), np.hypot(*m)
                if not (115 < far < 424 and -62 < way < 100):
                    continue
                roll, off = min((turn + 90 - way + 132) % 180 - 132, 46), abs((turn - way + 90) % 180 - 90)
                ways = [(0, roll)] if far < 310 or far < 335 and off < 22 else []  # further out the hand leans, and unless they close level one finger is too high then
                if far > 300 and off <= 45:  # one that lies askew turns as they close
                    ways.append((50 if far < 380 else 62, -90))
                for tilt, roll in ways:
                    span = size * np.cos(np.radians(off)) + other * np.sin(np.radians(off)) if tilt else size
                    for room in (16, 12, 7, 4):
                        wide = span + 2 * room
                        across = way + 90 if tilt else way + roll
                        ends = [((m + s * (wide / 2 + 5) * dirs(across)).tolist(), (12, 18), across) for s in (-1, 1)]
                        if wide < 76 and not any(cv2.rotatedRectangleIntersection(e, box(o))[0] for e in ends for o in others) and not beside(m, tilt, roll, wide, spare):
                            yield m, tilt, roll, wide, span
                            break
    swings = False
    for m, tilt, roll, wide, span in (g for spare in (5, 2) for g in grips(spare)):
        if hangs(m, tilt, roll, span) > thing["high"] - 5:
            swings = True
            continue
        jaws(wide)  # before it goes there: the place is that of the middle between the fingers
        try:
            reach(*m, 90, tilt, roll)  # it has to get up there again with it
            reach(*m, 40, tilt, roll)
            near = thing if not tilt and learnt("grip", thing) else closer(thing)  # the reflex looks for itself
            m = m + (near["x"] - thing["x"], near["y"] - thing["y"])
            reach(*m, 40, tilt, roll)
            break
        except Exception:  # out of reach like that
            pass
    else:
        raise RuntimeError("there the moving finger would close over it, not on it: it has to lie another way round, or nearer" if swings else f"the jaws don't get around what lies at ({thing['x']:.0f}, {thing['y']:.0f})")
    low = 0 if thing["high"] < 12 else thing["high"] / 3
    near = [o for o in others if np.hypot(o["x"] - thing["x"], o["y"] - thing["y"]) < 45]
    on_another = not thing.get("alone", True) and any(o.get("whole", True) and o["long"] * o["wide"] < .8 * thing["long"] * thing["wide"] for o in near)  # what lies under it shows less
    held = None
    if not tilt and not on_another and span < thing["wide"] + 8 and not thing.get("soft"):
        jaws(min(wide, thing["wide"] + 20))
        held = by_eye("grip", thing)
    for z in () if held is not None else (low + thing["high"] + 1, low) if on_another else (low,):  # or it would take both at once
        if sink(z, tilt) > z + thing["high"] + 10:
            reach(*m, 90, tilt, roll)
            raise RuntimeError(f"something stops the hand before it gets down to what lies at ({thing['x']:.0f}, {thing['y']:.0f}): maybe its cable, or a finger, on what stands beside it")
        held = jaws(0, gently=thing.get("soft", False))
        if held or z == low:
            break
        jaws(wide)
    try:
        reach(*m, 90, tilt, roll)
    except Exception:  # what stands beside it may only leave the way back to the arm
        reach(*(.92 * m), 90, tilt, roll)
    if held < 8 and not (held and jaws(0)):  # it lies on its side, or they only had an edge of it
        jaws(20)
        raise RuntimeError(f"the jaws missed what lies at ({thing['x']:.0f}, {thing['y']:.0f})")
    return held
