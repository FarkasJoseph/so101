def tip_flat(thing):
    "Tips a flat thing that stands on its long edge over, so that it lies flat. thing: what outlines(name, wrist=True) says of it: it looks too narrow then, and a little too long."
    a = np.radians(thing["turn"] + 90)
    side, at = np.array([np.cos(a), np.sin(a)]), np.array([thing["x"], thing["y"]], float)
    side *= np.sign(side @ at) or 1  # away from the arm first
    jaws(0)
    for s in (side, -side):
        try:
            reach(*(at - 30 * s), 60)
            stroke([(*(at - 30 * s), 18), (*(at + 30 * s), 18), (*(at + 30 * s), 60)], speed=80)
            return
        except Exception as no:
            why = no
    raise why
