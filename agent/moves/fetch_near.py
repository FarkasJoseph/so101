def fetch_near(n, to=None, turn=0, bias=8, tries=2):
    '''Takes number n, a small lying thing, and lays it at to, (x, y), or on the nearest bare place, also when it lies so close to the arm's base that the usual grip misses: then by its outer part, from straight above.
    needs: not t['stands'] and not t['open'] and not t['tipped'] and not held and 88 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 312 and t['x'] > (0.55 * -t['y'] if t['y'] < 0 else 0) and min(t['wide'] or 25, t['long'] or 25) <= 55 and (t['long'] or 25) <= 115 and (t['high'] or 10) <= 45
    gives: not held and not t['stands'] and (t['x'] ** 2 + t['y'] ** 2) ** 0.5 > 150 and ((t['x'] - was['x']) ** 2 + (t['y'] - was['y']) ** 2) ** 0.5 > 25
    why: Closing beside a thing's middle shoots it away; gripped a little beyond it, across the narrow side, low and from straight above, it stays between the fingers and lifts cleanly.
    also: Perhaps erasers, caps, small boxes or pens at the arm's foot; to= and turn= for sorting or lining up; first step before stand(), stacking or into(); clearing room near the base.
    fails: Listed as standing though it lies: put that right first. Tall things close by block the hand: move them away. Too far right or under the base: refused. Sign: jaws close empty.
    '''
    import math
    t = dict(numbered(n))
    name, why = t.get('name'), 'the jaws missed it'
    if t.get('stands') or t.get('open') or t.get('tipped') or (t.get('high') or 10) > 45:
        raise RuntimeError('it has to lie, be low, and not be open')
    if not 88 <= math.hypot(t['x'], t['y']) <= 312 or t['x'] <= (-0.55 * t['y'] if t['y'] < 0 else 0):
        raise RuntimeError('it lies where the hand cannot take it from above')
    size = lambda o: max(o.get('wide') or 25, 0 if o.get('stands') or o.get('open') else o.get('long') or 25) / 2
    rest = [(o['x'], o['y'], size(o), 45 if o.get('stands') or o.get('open') else 20) for o in [numbered(k) for k in list(desk.things) if k != n] if o.get('x') is not None]
    if to is None:
        spots = [(r * math.cos(math.radians(b)), r * math.sin(math.radians(b))) for r in range(190, 251, 10) for b in range(-45, 71, 5)]
        spots = [p for p in spots if math.hypot(p[0] - t['x'], p[1] - t['y']) > 50 and all(math.hypot(p[0] - x, p[1] - y) > s + size(t) + room for x, y, s, room in rest)]
        if not spots:
            raise RuntimeError('there is no bare place for it: clear one first')
        to = min(spots, key=lambda p: math.hypot(p[0] - t['x'], p[1] - t['y']))

    def down():
        lay(to[0], to[1], turn)
        there = [k for k in list(desk.things) if numbered(k).get('name') == name and numbered(k).get('x') is not None]
        if not there:
            raise RuntimeError('it is not in the list any more: look for it with see()')
        return min(there, key=lambda k: math.hypot(numbered(k)['x'] - to[0], numbered(k)['y'] - to[1]))

    for again in range(max(1, int(tries))):
        wide, high, along = t.get('wide') or 25, t.get('high') or 10, t.get('turn') or 0
        long = t.get('long') or wide
        if wide > long:
            wide, long, along = long, wide, along + 90
        if wide > 55:
            raise RuntimeError('it is too wide for the jaws')
        if math.hypot(t['x'], t['y']) > 145:  # there the usual grip does it
            taken = False
            try:
                hold(n)
                taken = True
            except RuntimeError as no:
                why = no
            if taken:
                return down()
        else:
            c, s = math.cos(math.radians(along)), math.sin(math.radians(along))
            if t['x'] * c + t['y'] * s < 0:
                c, s = -c, -s
            e, x, y = 0, t['x'], t['y']
            while math.hypot(x, y) < 97 - bias and e < long / 2 - 10:  # along it, to where the hand can point down
                e += 2
                x, y = t['x'] + e * c, t['y'] + e * s
            r = math.hypot(x, y)
            f = max(97, r + bias) / r  # the real hand comes down too near the base
            x, y = x * f, y * f
            roll = (along - math.degrees(math.atan2(y, x)) - 90 + 135) % 180 - 135
            jaws(min(100, wide + 35))
            for up in (60, 48, 38):
                try:
                    reach(x, y, max(up, high + 25), roll=roll)
                    break
                except Exception as no:
                    if up == 38:
                        raise RuntimeError('the hand does not get over it: %s' % no)
            sink(max(3, 0.4 * high))
            w = jaws(0) or 0
            out = max(1, 150 / math.hypot(x, y))
            if w >= max(4, 0.5 * wide):
                reach(x * out, y * out, 80, roll=roll)
                if (jaws(0) or 0) >= 0.4 * wide:
                    return down()
                why = 'it slipped out as it was lifted'
            jaws(min(100, wide + 35))
            reach(x * out, y * out, 80, roll=roll)
        see(t['x'], t['y'])
        near = [(math.hypot(o['x'] - t['x'], o['y'] - t['y']), k) for k, o in [(k, numbered(k)) for k in list(desk.things)] if o.get('name') == name and o.get('x') is not None and not o.get('stands')]
        if not near or min(near)[0] > 80:
            raise RuntimeError('it is not to be seen there any more: look for it with see()')
        n = min(near)[1]
        t = dict(numbered(n))
        if not 80 <= math.hypot(t['x'], t['y']) <= 320:
            break
    raise RuntimeError('it could not be taken: %s' % why)
