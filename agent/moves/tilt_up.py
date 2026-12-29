def tilt_up(n, out=250, tilt=55, z=72, back=-2, gap=45, bias=8, low=80, steps=8, top=112):
    '''Stands a light cup, number n, lying with its mouth away from the arm: pinches its upper rim gently, then in small steps lifts it and tilts the hand outwards, until its foot points down, sets it down out mm from the base, lets go.'''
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
    h = math.hypot(p, q)
    reach(p, q, z + 12, roll=roll)
    reach(p, q, 100, roll=roll)
    for k in range(1, steps + 1):
        f = k / steps
        g = (h + (out - h) * f) / h
        reach(p * g, q * g, 100 + (top - 100) * f, tilt=tilt * f, roll=roll)
    g = out / h
    print('left to go', feel(p * g, q * g, low, tilt=tilt, roll=roll))
    jaws(35)
    a, b = fingertips()[:2]
    reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 135, tilt=tilt, roll=roll)
    see(p * g, q * g)
