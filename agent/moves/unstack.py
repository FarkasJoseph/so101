def unstack(n, to=None, turn=0):
    '''Takes number n, which lies on another thing or leans on it, off that without dragging the pile, and lays it on bare desk at to, (x, y), with its long side at turn. Without to it finds a free place itself.
    needs: not t['stands'] and not t['open'] and not held and min(t['wide'], t['long'] or t['wide']) <= 75
    gives: not held and not t['stands'] and ((t['x'] - was['x']) ** 2 + (t['y'] - was['y']) ** 2) ** 0.5 > 25
    why: Jaws grip the narrow side above whatever lies beneath, then lift straight up from the actual grip point, so friction never drags the pile; leaning things need a low grip, stacked ones high.
    also: Clearing a cover before taking what is under it, sorting a heap piece by piece, spreading things to be seen, or setting one aside squarely with to and turn before stacking.
    fails: Thin, slippery or wide things, wrongly listed heights or outlines, crowded neighbours, no bare place. Signs: jaw width far from its width, or jaws closing further after lifting; too low drags the pile.
    '''
    import math

    def measure(k):
        o = numbered(k)
        wide = o.get('wide') or 25
        long = o.get('long') or wide
        along = o.get('turn') or 0
        if wide > long:
            wide, long, along = long, wide, along + 90
        return o['x'], o['y'], wide, long, o.get('high') or 10, along

    def within(px, py):
        return 120 <= math.hypot(px, py) <= 310 and -60 <= math.degrees(math.atan2(py, px)) <= 95

    t = dict(numbered(n))
    if t.get('stands') or t.get('open'):
        raise RuntimeError('it has to lie, and not be open')
    x, y, wide, long, high, along = measure(n)
    if wide > 75:
        raise RuntimeError('it is too wide for the jaws')
    if not within(x, y):
        raise RuntimeError('it lies where the hand cannot take it from above')
    own = math.hypot(long, wide) / 2
    others = []
    known = set(desk.things) - {n}
    for k in list(known):
        o = numbered(k)
        if o.get('x') is None or o.get('y') is None:
            continue
        ox, oy, w, l, h, a = measure(k)
        up = o.get('stands') or o.get('open')
        others.append((ox, oy, math.hypot(w, w if up else l) / 2, h, up, w, l, a))
    if to is None:
        spots = []
        for r in range(150, 261, 10):
            for b in range(-50, 81, 5):
                px, py = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
                far = math.hypot(px - x, py - y)
                if far > 40 and all(math.hypot(px - o[0], py - o[1]) > o[2] + own + 20 for o in others):
                    spots.append((far, px, py))
        if not spots:
            raise RuntimeError('there is no bare place for it: clear one first')
        to = min(spots)[1:]
    tx, ty = to[0], to[1]
    if not within(tx, ty):
        raise RuntimeError('the hand cannot lay it down at (%d, %d)' % (tx, ty))

    def covers(o):
        # whether the outlines really cross, by more than the few mm the list is off
        c, s = math.cos(math.radians(along)), math.sin(math.radians(along))
        d, e = math.cos(math.radians(o[7])), math.sin(math.radians(o[7]))
        for i in range(-4, 5):
            for j in range(-4, 5):
                u, v = i / 4 * max(0, long / 2 - 3), j / 4 * max(0, wide / 2 - 3)
                dx, dy = x + u * c - v * s - o[0], y + u * s + v * c - o[1]
                if abs(dx * d + dy * e) < o[6] / 2 and abs(dy * d - dx * e) < o[5] / 2:
                    return True
        return False

    close = [o for o in others if not o[4] and math.hypot(o[0] - x, o[1] - y) < o[2] + own]
    beside = min(45, max([o[3] for o in close] or [0]))
    under = min(45, max([o[3] for o in close if covers(o)] or [0]))
    low = max(2, 0.4 * high)
    if under:  # from the top down: too low drags what lies under it
        heights = [under + low, under / 2 + low, low, low]
    else:  # it lies on the desk or only leans: too high slips off, and a finger that comes down on its neighbour goes higher
        heights = [low, low, max(low, 0.6 * high)]
        if beside:
            heights.append(beside / 2 + low)
    lift = min(100, max(70, beside + high + 35))
    problem = 'the jaws missed it'
    got = False
    for z in heights:
        roll = (along - math.degrees(math.atan2(y, x)) - 90 + 135) % 180 - 135
        try:
            w = grip(n, z=z, roll=roll) or 0
            if not 0.5 * wide <= w <= 1.4 * wide + 6:
                raise RuntimeError('the jaws closed to %s mm, not on it' % w)
            a, b = fingertips()[:2]
            # straight up from where the hand really took it
            reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, lift, roll=roll)
            if (jaws(0) or 0) < 0.4 * wide:
                raise RuntimeError('it slipped out as it was lifted')
            got = True
            break
        except Exception as e:
            problem = e
            jaws(min(100, wide + 25))
            a, b = fingertips()[:2]
            reach((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, lift, roll=roll)
            # a miss moves it, and takes it off the list: look, and find it again
            see(x, y)
            if n not in desk.things:
                new = []
                for k in list(desk.things):
                    o = numbered(k)
                    if k in known or o.get('x') is None or o.get('y') is None or o.get('stands') or o.get('open'):
                        continue
                    far = math.hypot(o['x'] - x, o['y'] - y)
                    if far < 70:
                        new.append((o.get('name') != t.get('name'), far, k))
                if not new:
                    break
                n = min(new)[2]
            x, y, _, _, _, along = measure(n)
            if not within(x, y):
                break
    if not got:
        raise RuntimeError('it could not be taken off: %s' % problem)
    reach(tx, ty, lift, roll=roll)
    lay(tx, ty, turn)
    there = [k for k in list(desk.things) if numbered(k).get('x') is not None and numbered(k).get('y') is not None]
    same = [k for k in there if numbered(k).get('name') == t.get('name')] or there
    return min(same, key=lambda k: math.hypot(numbered(k)['x'] - tx, numbered(k)['y'] - ty))
