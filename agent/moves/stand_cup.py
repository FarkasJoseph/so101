def stand_cup(n, height=0.75, step=10, tries=3):
    '''Stands an open thing like a cup, number n, that has fallen on its side, upright again where it lies: one fingertip draws the upper rim back over the foot in small steps, without pinching the wall.
    needs: t['tipped'] and not held and t['turn'] is not None and 40 <= (t['long'] or 0) <= 100 and 40 <= (t['wide'] or 0) <= 125 and 150 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 250
    gives: not held and t['open'] and not t['tipped'] and (t['pressed'] or 0) < 15
    why: A fingertip inside the mouth pulls the upper rim back over the foot; the foot's edge is the pivot. Small steps let a light, hollow thing tip instead of shooting away.
    also: Perhaps jars, beakers, small pots or tins, as a step before pouring, filling or stacking; lower height for heavier walls, smaller step for slippery or very light things.
    fails: Open end judged wrongly, mouth too narrow for a fingertip, neighbours within the jaws' sweep, or a round thing rolling off. Pinching fully shut bends soft walls and shifts it.
    '''
    import math
    t = dict(numbered(n))
    name = t.get('name')
    if not t.get('tipped') or t.get('turn') is None:
        raise RuntimeError('it has to be an open thing that lies on its side, with its open end known: tell that with name()')
    if not 150 <= math.hypot(t['x'], t['y']) <= 250:
        raise RuntimeError('it has to lie between 150 and 250 mm from the base')
    if not 40 <= t['long'] <= 100 or not 40 <= t['wide'] <= 125:
        raise RuntimeError('it is too small or too large to be stood up like that')

    def look(x, y):
        # its number and what the list says of it after a look from near
        see(x, y)
        near = [(math.hypot(numbered(k)['x'] - x, numbered(k)['y'] - y), k) for k in list(desk.things) if numbered(k).get('name') == name and numbered(k).get('x') is not None]
        if not near or min(near)[0] > 150:
            raise RuntimeError('it is not to be seen there any more: look for it with see()')
        k = min(near)[1]
        return k, dict(numbered(k))

    n, t = look(t['x'], t['y'])
    for again in range(max(1, int(tries))):
        if t.get('open'):
            return n
        x, y, long, wide = t['x'], t['y'], t['long'], t['wide']
        if not t.get('tipped') or t.get('turn') is None or not 130 <= math.hypot(x, y) <= 265:
            break
        c, s = math.cos(math.radians(t['turn'])), math.sin(math.radians(t['turn']))
        roll = (t['turn'] - math.degrees(math.atan2(y, x)) + 135) % 360 - 135
        if roll > 50:  # then the finger that stays still is the one at the rim
            roll -= 180
        gap = min(100, long + 24)
        back = long / 2 + 18 - gap  # where the finger over the foot stays, along the axis
        z = height * wide  # over the foot's wall, under the upper rim
        jaws(gap)
        for up in (108, z):
            m = back + gap / 2
            reach(x + m * c, y + m * s, up, roll=roll)
        while gap > 6:  # not to 0: it stands by then, and pinching bends the wall and shifts it
            gap = max(6, gap - step)
            jaws(gap)
            m = back + gap / 2
            reach(x + m * c, y + m * s, z, roll=roll)
        jaws(30)
        a, b = fingertips()[:2]
        reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 109, roll=roll)
        n, t = look(x, y)
    if t.get('open'):
        return n
    raise RuntimeError('it still does not stand: look where it lies now')
