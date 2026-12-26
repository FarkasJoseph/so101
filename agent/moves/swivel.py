def swivel(thing, deg):
    "Presses the closed fingertips on the middle of a flat thing and turns it on the spot by that many deg, anticlockwise from above, up to 140. thing: what look_closer() says of it. For what lies so that the jaws can't close across it, or to turn it where it lies."
    x, y = thing["x"], thing["y"]
    start = float(np.clip(-35 - deg / 2, -105, 35))  # the wrist goes from -110 to 40
    jaws(0)
    reach(x, y, 45, 0, start)
    sink(0)  # until it rests on the thing, however high that is
    twist(deg)
    reach(x, y, 60, 0, start + deg)
