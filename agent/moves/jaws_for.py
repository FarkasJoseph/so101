def jaws_for(x, y, turn):
    "Which way the jaws close, in deg, across a thing whose long side is at turn deg at (x, y) mm, so that the wrist gets there."
    import math
    a = math.degrees(math.atan2(y, x))
    for c in (turn - 270, turn - 90, turn + 90):
        if -109.5 <= c - a <= 39.5:
            return c
    raise RuntimeError("The wrist can't turn that far there.")
