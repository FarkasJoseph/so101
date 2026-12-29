def raise_cup(n, z=None, back=None, gap=None, bias=8, tries=2):
    '''Stands a light open cup, number n, that lies on its side, upright: pinches its upper rim gently from above, one finger in the mouth, lifts it so that the foot swings down, and sets it down. Looks, and tries again if it still lies.
    needs: t['tipped'] and not held and t['turn'] is not None and 35 <= (t['long'] or 0) <= 115 and 35 <= (t['wide'] or 0) <= 120 and 130 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 265
    gives: not held and t['open'] and not t['tipped'] and (t['pressed'] or 0) < 15
    why: Pinched gently at its upper rim, a light hollow thing hangs from the fingers; its foot swings down or pivots on the desk, provided it is no longer than its mouth is wide.
    also: Perhaps bowls, pots, tins or lampshades lying on their side, before filling, pouring or stacking; larger bias if the hand lands short; rim pinch alone to carry light open things.
    fails: Slender things slip out or roll off; mouth away from the arm falls back at release, seen on the real arm. Signs: outline or open end wrong, thing moving before jaws close.
    '''
    import math
    t = dict(numbered(n))
    if not t.get('tipped') or t.get('turn') is None:
        raise RuntimeError('it has to be an open thing on its side, with its open end known: tell that with name()')
    if not 35 <= (t.get('long') or 0) <= 115 or not 35 <= (t.get('wide') or 0) <= 120:
        raise RuntimeError('it is too small or too large for that')
    if not 130 <= math.hypot(t['x'], t['y']) <= 265:
        raise RuntimeError('it has to lie between 130 and 265 mm from the base')
    what = t.get('name')
    for again in range(max(1, int(tries))):
        x, y, long, wide = t['x'], t['y'], t['long'], t['wide']
        r = math.hypot(x, y)
        ax, ay = x + bias * x / r, y + bias * y / r  # the real hand comes down too near the base
        c, s = math.cos(math.radians(t['turn'])), math.sin(math.radians(t['turn']))
        roll = (t['turn'] - math.degrees(math.atan2(ay, ax)) + 135) % 360 - 135
        if roll > 50:
            roll -= 180
        high = 0.81 * wide if z is None else z  # just under the upper rim
        wide_open = max(30, 0.58 * long) if gap is None else gap
        m = 0.24 * long if back is None else back + wide_open / 2
        jaws(wide_open)
        for up in (108, high):
            reach(ax + m * c, ay + m * s, up, roll=roll)
        jaws(0, gently=True)
        a, b = fingertips()[:2]
        p, q = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        reach(p, q, max(high, min(105, high + 0.24 * wide)), roll=roll)
        feel(p, q, 0.75 * long, roll=roll)  # until its foot is on the desk
        jaws(35)
        a, b = fingertips()[:2]
        reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 109, roll=roll)
        see(x, y)
        near = [(math.hypot(o['x'] - x, o['y'] - y), k) for k, o in [(k, numbered(k)) for k in list(desk.things)] if o.get('name') == what and o.get('x') is not None]
        if not near or min(near)[0] > 170:
            raise RuntimeError('it is not to be seen there any more: look for it with see()')
        n = min(near)[1]
        t = dict(numbered(n))
        if t.get('open') and not t.get('tipped'):
            return n
        if not t.get('tipped') or t.get('turn') is None or not 130 <= math.hypot(t['x'], t['y']) <= 265:
            raise RuntimeError('it still does not stand: look where it lies now')
    return stand_cup(n, height=0.6, step=7)
