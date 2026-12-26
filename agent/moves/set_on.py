def set_on(at, to, top, wide=40, grip=8, roll=0):
    "Takes a round thing, like a roll of tape, at `at` mm and sets it on a tower at `to` mm that is about `top` mm high."
    jaws(min(wide + 16, 58))
    reach(*at, 65, roll=roll)
    if feel(*at, grip, roll=roll) > 4:
        reach(*at, 100, roll=roll)
        raise RuntimeError("a finger came down on it or beside it")
    w = jaws(0, gently=True)
    if w < 10:
        raise RuntimeError("the jaws shut on nothing")
    print(f"it is {w:.0f} mm wide")
    reach(*at, 110, roll=roll)
    reach(*to, 110, roll=roll)
    left = feel(*to, top + grip - 1, roll=roll)
    z = top + grip - 1 + left
    print(f"it stopped with the fingertips {z:.0f} mm up")
    jaws(w + 10)
    reach(*to, 115, roll=roll)
