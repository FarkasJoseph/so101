def drag(thing, x, y):
    "Presses a fingertip on a flat thing and pulls it over the desk, until its middle is about at (x, y) mm. thing: what outline(), outlines() or look_closer() says of it. For what the jaws can't take where it lies: close to the base, out to 43 cm, turned so that the wrist can't follow, or with others against it. Also to clear a place."
    middle, turn = np.array([thing["x"], thing["y"]]), np.radians(thing["turn"])
    long, wide = max(0, thing["long"] / 2 - 5) * np.array([np.cos(turn), np.sin(turn)]), max(0, thing["wide"] / 2 - 6) * np.array([-np.sin(turn), np.cos(turn)])
    spots = [middle + i * long + j * wide for i in (0, -.5, .5, -1, 1) for j in (0, -1, 1)]
    a = min(spots, key=lambda p: max(113 - np.hypot(*p), np.hypot(*p) - 405, 0))  # its middle, or what of it the finger gets to
    b, far = a + (x, y) - middle, np.hypot(*a)
    if not 112 < far < 428:
        raise RuntimeError(f"a fingertip can't get to it, {far / 10:.0f} cm out")

    def low(p):
        return thing["high"] - 1 + .05 * max(0, np.hypot(*p) - 280)  # further out the arm hangs lower than it thinks
    legs = [(a, b, 50 if max(far, np.hypot(*b)) > 318 else 0)] if far < 406 else [(a, a * 340 / far, 62), (a * 340 / far, b, 50)]  # so far out only a flat hand gets there, and nearer it can't be
    jaws(0)
    for p, q, tilt in legs:
        reach(*p, 45, tilt)
        stroke([(*p, 45), (*p, low(p)), (*q, low(q)), (*q, 45)], tilt=tilt, speed=50)
