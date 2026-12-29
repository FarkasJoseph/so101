def rim_up(n, z=74, back=-4, gap=45, bias=8):
    '''Stands a light open cup, number n, that lies on its side, upright: pinches its upper rim gently from above, one finger in the mouth, lifts it a little and sets it down. bias: mm farther out, for the hand's error.'''
    import math
    t = dict(numbered(n))
    x, y = t['x'], t['y']
    r = math.hypot(x, y)
    x, y = x + bias * x / r, y + bias * y / r
    c, s = math.cos(math.radians(t['turn'])), math.sin(math.radians(t['turn']))
    roll = (t['turn'] - math.degrees(math.atan2(y, x)) + 135) % 360 - 135
    if roll > 50:
        roll -= 180
    jaws(gap)
    m = back + gap / 2
    for up in (108, z):
        reach(x + m * c, y + m * s, up, roll=roll)
    jaws(0, gently=True)
    a, b = fingertips()[:2]
    p, q = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    reach(p, q, min(105, z + 22), roll=roll)
    feel(p, q, 58, roll=roll)
    jaws(35)
    a, b = fingertips()[:2]
    reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 109, roll=roll)
    see(x, y)
