def fetch_right(n, to=None, tilt=40, tries=4):
    '''Brings number n, a small lying thing, to a bare place in front of the arm, or to `to`, (x, y), also when it lies further right than the base can turn: then the leaning hand reaches past it with the finger that moves, and closes.
    needs: not t['stands'] and not t['open'] and not held and (t['x'] > 0.1 * -t['y'] if t['y'] < 0 else t['x'] > 0.1 * t['y']) and 135 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 310 and (t['wide'] or 25) <= 45 and (t['long'] or 25) <= 85 and (t['high'] or 10) <= 40
    gives: not held and not t['stands'] and t['y'] > -1.8 * t['x'] and ((t['x'] - was['x']) ** 2 + (t['y'] - was['y']) ** 2) ** 0.5 > 15
    why: Only the still finger is bound by the base's turning limit; the moving one reaches past it. Leaning the hand and rolling it inward lowers that finger, which drags the thing in.
    also: Perhaps erasers, caps, pens or small boxes beside the base; first step before stand(), into() or stacking, with to= for the place; or simply clearing a small thing out of the way.
    fails: Very thin things slip under the fingers; beyond about 84 deg right nothing reaches. Tall or open things close by get knocked. Signs: jaws close on nothing, 'does not get around it'.
    '''
    import math
    cs = lambda d: (math.cos(math.radians(d)), math.sin(math.radians(d)))
    t = dict(numbered(n))
    name, why = t.get('name'), 'it still lies too far to the right'
    if t.get('stands') or t.get('open'):
        raise RuntimeError('it has to lie, and not be open')
    rest = []
    for k in list(desk.things):
        o = numbered(k)
        if k != n and o.get('x') is not None:
            up = o.get('stands') or o.get('open') or (o.get('high') or 10) > 40
            rest.append((o['x'], o['y'], max(o.get('wide') or 25, 0 if o.get('stands') or o.get('open') else o.get('long') or 25) / 2, up))
    own = max(t.get('long') or 25, t.get('wide') or 25) / 2
    spots = [(r * cs(b)[0], r * cs(b)[1]) for r in range(190, 261, 10) for b in range(-50, 61, 5)]
    spots = [p for p in spots if math.hypot(p[0] - t['x'], p[1] - t['y']) > 40 and all(math.hypot(p[0] - x, p[1] - y) > s + own + (45 if up else 25) for x, y, s, up in rest)]
    if not spots:
        raise RuntimeError('there is no bare place for it: clear one first')
    spot = min(spots, key=lambda p: math.hypot(p[0] - t['x'], p[1] - t['y']))

    def find(px, py):
        # its number, by a look there
        near = [(math.hypot(o['x'] - px, o['y'] - py), k) for k, o in [(k, numbered(k)) for k in list(desk.things)] if o.get('name') == name and o.get('x') is not None and not o.get('stands')]
        if not near or min(near)[0] > 90:
            raise RuntimeError('it is not to be seen there: look for it with see()')
        return min(near)[1]

    def lean(low):
        # takes it with the leaning hand, or drags it nearer. Returns where it should be then
        x, y, wide, high = t['x'], t['y'], t.get('wide') or 25, t.get('high') or 10
        long, z = t.get('long') or wide, max(3, 0.5 * high + 3 - low)
        half = lambda d: abs(cs(d - (t.get('turn') or 0))[0]) * long / 2 + abs(cs(d - (t.get('turn') or 0))[1]) * wide / 2
        ways = []
        for roll in range(-135, -84, 10):
            e = half(roll - 70)  # the jaws close about that way there, the base being at its limit
            for w in range(int(2 * e + 32), 99, 8):
                for s in range(0, int(w / 2 - e) - 5, 5):
                    ways.append((e + 0.3 * w + 0.4 * s, roll, w, s))
        at = None
        for _, roll, w, s in sorted(ways):
            c = cs(roll - 70)
            mx, my = x - s * c[0], y - s * c[1]
            if any(math.hypot(mx + f * c[0] - ox, my + f * c[1] - oy) < size + (25 if up else 10) for ox, oy, size, up in rest for f in (-w * 0.6, w * 0.6)):
                continue
            try:
                jaws(w)
                reach(mx, my, high + 38, tilt=tilt, roll=roll)
                reach(mx, my, z, tilt=tilt, roll=roll)
                at = roll
                break
            except Exception:
                pass
        if at is None:
            raise RuntimeError('the leaning hand does not get around it there')
        got = (jaws(0) or 0) >= 4
        a, b = fingertips()[:2]
        px, py = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if got:
            reach(px + 8, py + 4, z + 35, tilt=tilt, roll=at)
            f = max(1, 200 / math.hypot(px + 8, py + 4))
            reach((px + 8) * f, (py + 4) * f, 110, tilt=tilt, roll=at)  # over what stands
            reach(spot[0], spot[1], 110, tilt=tilt, roll=at)
            reach(spot[0], spot[1], z + 3, tilt=tilt, roll=at)
            px, py = spot
        jaws(45)
        a, b = fingertips()[:2]
        reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z + 50, tilt=tilt, roll=at)
        return px, py

    low = 0
    for again in range(max(1, int(tries))):
        if t['x'] > 0 and t['y'] > -2 * t['x']:
            goal = to or spot
            taken = False
            try:
                hold(n)
                taken = True
            except Exception as no:
                why = no
            if taken:
                lay(goal[0], goal[1])
                return find(*goal)
            see(t['x'], t['y'])
            n = find(t['x'], t['y'])
            t = dict(numbered(n))
            if t['y'] > -1.3 * t['x']:
                continue
        px, py = lean(low)
        low += 2
        see(px, py)
        new = find(px, py)
        if new != n:
            desk.things.pop(n, None)
        n, t = new, dict(numbered(new))
        if to is None and t['x'] > 0 and t['y'] > -1.7 * t['x']:
            return n
    raise RuntimeError('it could not be fetched: %s' % why)
