def press_in(n, to=270, tries=7):
    '''Fetches number n, a low flat thing at the edge of reach, also one that lies crosswise: comes straight down on its nearer end with the closed fingertips, presses firmly, and draws it nearer in short pulls with a look after each, to about `to` mm from the base.
    needs: not t['stands'] and not t['open'] and not held and (t['high'] or 10) <= 30 and (t['long'] or 0) >= 25 and (t['high'] or 10) <= 0.75 * (t['wide'] or 25) and 240 <= to <= 360 and to + 45 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 440
    gives: not held and not t['stands'] and (t['x'] ** 2 + t['y'] ** 2) ** 0.5 < (was['x'] ** 2 + was['y'] ** 2) ** 0.5 - 40
    why: Pressed firmly from straight above near its closer end, a low flat thing grips the fingertip better than the desk, so it follows; sweeping its end sideways only drove it outwards.
    also: Perhaps cards, coasters, thin books, lids, folded cloths or flat tools; to=350 merely to bring something within grip; first step before hold(), stand() or stacking; maybe freeing one from a crowded edge.
    fails: Only imagined so far, never on the real arm. Slick, domed, tall or brittle things, neighbours in the lane, near end beyond 43 cm. Sign: distance hardly shrinks after the first pull.
    '''
    import math
    t = dict(numbered(n))
    first = r = math.hypot(t['x'], t['y'])
    high, wide = t.get('high') or 10, t.get('wide') or 25
    long = t.get('long') or wide
    if t.get('stands') or t.get('open') or high > 30 or high > 0.75 * wide:
        raise RuntimeError('it has to lie flat, and be low')
    if not 240 <= to <= 360 or not to + 45 <= r <= 440:
        raise RuntimeError('it has to lie at least 45 mm further out than it shall come, and 440 mm at most')
    way = math.atan2(t['y'], t['x'])
    if not -60 <= math.degrees(way) <= (54 if r > 365 else 95):
        raise RuntimeError('the arm must not go that far out there')
    for k in list(desk.things):
        o = numbered(k)
        if k == n or o.get('x') is None or o.get('y') is None:
            continue
        up = o.get('stands') or o.get('open') or (o.get('high') or 10) > 40
        size = (o.get('wide') or 25) / 2 if up else max(o.get('long') or 25, o.get('wide') or 25) / 2
        u = o['x'] * math.cos(way) + o['y'] * math.sin(way)
        v = abs(o['y'] * math.cos(way) - o['x'] * math.sin(way))
        mine = abs(math.sin(math.radians(t.get('turn') or 0) - way)) * long / 2 + wide / 4
        if to - (130 if up else 40) - size < u < r and v < size + (max(45, mine) if up else mine):
            raise RuntimeError('number %s lies in its way: that has to go first' % k)
    deep, inset = 0.6, 10
    for again in range(max(1, int(tries))):
        a, r = math.radians(t.get('turn') or 0), math.hypot(t['x'], t['y'])
        e = max(0, long / 2 - inset)
        x, y = min([(t['x'] + s * e * math.cos(a), t['y'] + s * e * math.sin(a)) for s in (1, -1)], key=lambda c: math.hypot(*c))
        q, b = math.hypot(x, y), math.atan2(y, x)
        if q > 432:
            raise RuntimeError('even its near end lies too far out: somebody has to push it nearer')
        c, s = math.cos(b), math.sin(b)
        z = max(3, deep * high)
        jaws(0)
        reach((q - 5) * c, (q - 5) * s, high + 32, tilt=60)
        feel(q * c, q * s, z, tilt=65)  # straight down and firmly: reach() only slides over it
        far = min(56, r - to + 5)
        steps = max(1, math.ceil(far / 8))
        for i in range(1, steps + 1):
            p = q - far * i / steps
            reach(p * c, p * s, z, tilt=62)
        p = max(170, p - 24)
        reach(p * c, p * s, high + 52, tilt=45)
        f = min(1, 370 / r)
        see(t['x'] * f, t['y'] * f)
        near = []
        for k in list(desk.things):
            o = numbered(k)
            if o.get('name') == t.get('name') and o.get('x') is not None and not o.get('stands'):
                d = math.hypot(o['x'] - t['x'], o['y'] - t['y'])
                if d < 110:
                    near.append((k != n, d, k))
        if not near:
            raise RuntimeError('it is not to be seen any more: look for it with see()')
        n = min(near)[2]
        t = dict(numbered(n))
        now = math.hypot(t['x'], t['y'])
        if now < to + 20 and now < first - 45:
            return n
        if now > r - 12:  # the tips slid over it: lower, and more towards its middle
            deep, inset = max(0.3, deep - 0.15), inset + 5
    if math.hypot(t['x'], t['y']) < first - 45:
        print('it came nearer, but not all the way')
        return n
    raise RuntimeError('it could not be drawn nearer: the fingertips slide over it')
