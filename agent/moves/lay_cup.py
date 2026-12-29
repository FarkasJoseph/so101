def lay_cup(n, k=0.62, tilt=70, to=215, tries=3):
    '''Lays an open thing that stands upside down, like a clear cup, on its side, mouth away from the arm: grips it gently front and back from above, leans the hand outwards while rising, and opens slowly. Draws it nearer first if it stands far out. Looks, and tries again.
    needs: t['hollow'] and not held and 46 <= (t['long'] or 0) <= 116 and 44 <= (t['wide'] or 0) <= 116 and t['long'] >= 0.74 * t['wide'] and 125 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 375 and t['x'] > 0 and t['y'] >= -1.6 * t['x'] and (t['y'] <= 1.2 * t['x'] or (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 280)
    gives: not held and t['tipped'] and not t['hollow'] and (t['pressed'] or 0) < 25
    why: Gripped front and back, a round thing can't swing between the fingers as it does when gripped across, so it leans with the hand; let go tilted, it falls onto its side.
    also: Perhaps tipping pots, jars, tins or lampshades; first step before roll_cup() and raise_cup() to turn something right way up; smaller tilt for tall things, to= for where it is drawn first.
    fails: Low wide things squirt out; 8 mm sideways error squeezes them away, so correct the list first. Squeezes 13 to 23 N: not for brittle walls. Sign: jaw width well below expected.
    '''
    # jaws(0, gently=True) squeezes it as a whole with 13 to 23 N: a real thin clear cup came out of that unharmed
    import math
    t = dict(numbered(n))
    if not t.get('hollow'):
        raise RuntimeError('it has to be an open thing that stands upside down: tell that with name()')
    name, h, w = t.get('name'), t.get('long') or 0, t.get('wide') or 0
    if not 46 <= h <= 116 or not 44 <= w <= 116 or h < 0.74 * w:
        raise RuntimeError('it is too small, too large or too low for its width for that')
    at = lambda q, a: (q * math.cos(a), q * math.sin(a))
    place = lambda o: (math.hypot(o['x'], o['y']), math.atan2(o['y'], o['x']))
    if not 125 <= place(t)[0] <= 375:
        raise RuntimeError('it has to stand 125 to 375 mm from the base')
    rest = [numbered(j) for j in list(desk.things) if j != n]
    rest = [(o['x'], o['y'], max(o.get('wide') or 25, o.get('long') or 25) / 2) for o in rest if o.get('x') is not None]

    def find(x, y):
        see(x, y)
        near = [(math.hypot(o['x'] - x, o['y'] - y), j) for j, o in [(j, numbered(j)) for j in list(desk.things)] if o.get('name') == name and o.get('x') is not None]
        if not near or min(near)[0] > 260:
            raise RuntimeError('it is not to be seen there: look for it with see()')
        return min(near)[1]

    gap = min(100, 0.76 * w + 31)
    n = find(t['x'], t['y'])  # 8 mm aside, and the jaws squeeze it out sideways
    for again in range(max(1, int(tries))):
        t = dict(numbered(n))
        if t.get('tipped'):
            return n
        d, b = place(t)
        if d > 250:  # too far out to be gripped from above: closed fingertips behind it draw it in
            s, z = min(425, d + 0.5 * w + 4), 0.8 * h
            jaws(0)
            reach(*at(d - 40, b), max(150, h + 60), tilt=45)
            reach(*at(s, b), h + 40, tilt=52)
            feel(*at(s, b), z, tilt=52)
            e = to + 0.68 * w  # the hand itself takes up room before the tips
            stroke([at(s - 8, b) + (z,), at(e, b) + (z,)], tilt=52, speed=50)
            reach(*at(e + 12, b), h + 40, tilt=52)
            n = find(*at(to, b))
            d, b = place(numbered(n))
        # it comes to lie past what stands at the arm's right, and on bare desk
        ways = [math.radians(a) for a in range(4, 46, 3)]
        if math.radians(4) < b < math.radians(45):
            ways.append(b)
        ways = [a for a in ways if all(math.hypot(at(330, a)[0] - x, at(330, a)[1] - y) > size + max(h, w) / 2 + 20 for x, y, size in rest)]
        if not ways:
            raise RuntimeError('there is no bare place to lay it: clear one first')
        c = min(ways, key=lambda a: abs(a - b))
        z = min((k, k - 0.12, k + 0.1)[again % 3] * h, h - 17)  # the finger that moves is the higher one
        jaws(gap)
        reach(*at(d + 4, b), min(108, h + 28), roll=0)
        feel(*at(d + 4, b), z, roll=0)
        g = jaws(0, gently=True) or 0
        if g < 0.3 * w:
            jaws(gap)
            feel(*at(d + 4, b), min(108, h + 28), roll=0)
            n = find(*at(d, b))
            continue
        r = max(285, min(d + 62, 305))
        up = max(z + 8, w / 2 + 14)  # so that its rim clears the desk as it turns
        for i in range(1, 9):  # first upwards and leaning, then round to where it shall lie
            f = i / 8
            reach(*at(d + 4 + (r - d - 4) * f, b + (c - b) * max(0, 2 * f - 1)), z + (up - z) * min(1, i / 3), tilt=tilt * f, roll=0)
        o = g
        while o < 97:  # slowly, or it springs away
            o = min(97, o + 4)
            jaws(o)
        for more in (0, 15, 30, 45):  # straight back out from around it
            try:
                feel(*at(r - 50, c), up + more, tilt=60, roll=0)
                break
            except Exception:
                pass
        reach(*at(200, c), 120, tilt=45, roll=0)
        n = find(*at(r + 30, c))
    if not numbered(n).get('tipped'):
        raise RuntimeError('it does not lie on its side: look, and put the list right')
    return n
