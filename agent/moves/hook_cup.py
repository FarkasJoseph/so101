def hook_cup(n, dist=80, z=60, tilt=40, past=25, step=12):
    '''Draws a light cup, number n, lying with its mouth away from the arm, nearer: lowers the closed fingertips behind its upper rim and pulls them back along its axis by dist mm in small steps. Where the hand can't get there with that tilt, it leans more, and starts as much further behind the rim as the leaning hand needs to clear it.'''
    import math
    t = dict(numbered(n))
    c, s = math.cos(math.radians(t['turn'])), math.sin(math.radians(t['turn']))
    half = (t['long'] or 77) / 2
    jaws(0)
    first = None
    lean, behind = tilt, past
    while True:
        x, y = t['x'] + (half + behind) * c, t['y'] + (half + behind) * s
        try:
            reach(x, y, 125, tilt=lean)
            reach(x, y, z, tilt=lean)
            break
        except Exception as e:
            if "can't get to" not in str(e):
                raise
            first = first or e
            lean += 5
            if lean > 65 or tilt <= 0:
                raise first
            # a hand that leans more passes lower over the rim
            behind = past * math.tan(math.radians(lean)) / math.tan(math.radians(tilt))
    d = 0
    while d < dist + behind:
        d += step
        reach(x - d * c, y - d * s, z, tilt=lean)
    reach(x - (d - 15) * c, y - (d - 15) * s, z, tilt=lean)
    reach(x - (d - 15) * c, y - (d - 15) * s, 125, tilt=lean)
    see(x - (d + 30) * c, y - (d + 30) * s)
