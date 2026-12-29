def roll_cup(n, by=None, apex=None, speed=25, hold=4):
    '''Rolls a fallen tapered cup, number n, by `by` deg about the point where its sides would meet (positive: mouth turns counter-clockwise), with a closed fingertip that then stays as a stop. Without by it brings the mouth sideways to the arm, ready for raise_cup().
    needs: t['tipped'] and not held and t['turn'] is not None and 35 <= (t['long'] or 0) <= 115 and 45 <= (t['wide'] or 0) <= 140 and 110 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 300
    gives: not held and t['tipped'] and t['turn'] is not None and abs((t['turn'] - was['turn'] + 180) % 360 - 180) > 15 and ((t['x'] - was['x']) ** 2 + (t['y'] - was['y']) ** 2) ** 0.5 > 25 and (t['pressed'] or 0) < 15
    why: A tapered round thing on its side rolls in a circle about where its sides would meet; pushed low from beside it turns without squeezing, and a waiting fingertip stops it rolling back.
    also: Perhaps cones, lampshades, flowerpots or tapered bottles; by= to point an end somewhere, apex= large for nearly straight cylinders; fetching round things from beside the base; first step before raise_cup() or stand_cup().
    fails: Refuses where neighbours or reach leave no free arc. Straight or oddly tapered things leave the circle; wrong outline or turn makes the finger miss. Sign: still rocking, or list place unchanged: look again.
    '''
    import math
    t = dict(numbered(n))
    if not t.get('tipped') or t.get('turn') is None:
        raise RuntimeError('it has to be an open thing on its side, with its open end known: tell that with name()')
    x, y, a, wide, long = t['x'], t['y'], t['turn'], t.get('wide') or 0, t.get('long') or 0
    if not 45 <= wide <= 140 or not 35 <= long <= 115:
        raise RuntimeError('it is too small or too large for that')
    # from its middle to where its sides would meet, for a foot about 0.6 as wide as the mouth
    R = apex or math.hypot(2 * long, 0.4 * wide)
    side = math.degrees(math.asin(min(0.9, 0.4 * wide / R)))  # half its width there, seen from that point
    z = 0.33 * wide
    ax, ay = x - R * math.cos(math.radians(a)), y - R * math.sin(math.radians(a))

    def p(d, f=1):
        q = math.radians(d)
        return ax + f * R * math.cos(q), ay + f * R * math.sin(q)

    others = [numbered(k) for k in list(desk.things) if k != n]
    others = [(o['x'], o['y'], max(o.get('wide') or 25, o.get('long') or 25) / 2) for o in others if o.get('x') is not None and o.get('y') is not None]

    def way(d):
        # the fingertip's path for that turn, or None if it can't go there or something is in the way
        g = 1 if d > 0 else -1
        k = int(abs(d) / 5) + 3
        for i in range(k + 1):
            cx, cy = p(a + d * i / k)
            if i and not 100 <= math.hypot(cx, cy) <= 325 or any(math.hypot(ox - cx, oy - cy) < min(size + max(wide, long) / 2 + 5, math.hypot(ox - x, oy - y) - 1) for ox, oy, size in others):
                return None
        s1 = a + d - g * (side + math.degrees(7 / R))
        for room in (60, 40):  # mm beside it, where the finger goes down
            for f in (1, 1 + 0.2 * long / R, 1 - 0.2 * long / R):  # or a little nearer to its mouth or its foot
                s0 = a - g * (side + math.degrees(room / R))
                tips = [p(s0 + (s1 - s0) * i / k, f) for i in range(k + 1)]
                if any(not 98 <= math.hypot(*c) <= 308 or not -60 <= math.degrees(math.atan2(c[1], c[0])) <= 97 for c in tips):
                    continue
                if any(math.hypot(ox - c[0], oy - c[1]) < size + 10 for ox, oy, size in others for c in tips):
                    continue
                return g, s1, f, tips
        return None

    def askew(d):
        # how far its mouth is from sideways then, and its place from where raise_cup() works
        ex, ey = p(a + d)
        rel = abs((a + d - math.degrees(math.atan2(ey, ex)) + 180) % 360 - 180)
        r = math.hypot(ex, ey)
        return abs(rel - 90) + max(0, 150 - r, r - 250)

    turns = [by] if by else [s * d for d in range(22, 95, 4) for s in (1, -1) if math.radians(d) * R > 38]
    turns = [d for d in turns if way(d)]
    if not turns:
        raise RuntimeError('there is no free way within reach to roll it')
    by = min(turns, key=askew)
    g, s1, f, tips = way(by)

    def above(c):
        # over that place, but where the hand can be high enough
        r = math.hypot(*c)
        m = max(155, min(250, r)) / r
        reach(c[0] * m, c[1] * m, 88, tilt=0)

    jaws(0)
    above(tips[0])
    reach(tips[0][0], tips[0][1], z, tilt=0)
    stroke([c + (z,) for c in tips], tilt=0, speed=speed)
    wait(hold)  # it rolls to and fro: the fingertip keeps it from coming back
    back = [p(s1 - g * math.degrees(8 * i / R), f) for i in range(1, 7)]
    back = [c for c in back if 98 <= math.hypot(*c) <= 308]
    if back:
        stroke([c + (z,) for c in back], tilt=0, speed=12)
    above(fingertips()[0][:2])
    ex, ey = p(a + by)
    m = min(1, 300 / math.hypot(ex, ey))
    see(ex * m, ey * m)
    there = [(math.hypot(o['x'] - ex, o['y'] - ey), k) for k, o in [(k, numbered(k)) for k in list(desk.things)] if o.get('name') == t.get('name') and o.get('x') is not None]
    if not there or min(there)[0] > 170:
        raise RuntimeError('it is not to be seen where it was rolled: look for it with see()')
    k = min(there)[1]
    if math.hypot(numbered(k)['x'] - x, numbered(k)['y'] - y) < 15:
        raise RuntimeError('the list has it where it was: look, and put that right with name()')
    return k
