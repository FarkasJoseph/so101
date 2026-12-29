def push_away(n, tool=None, to=None, speed=60):
    '''Pushes number n, a low lying thing, straight outwards over the desk, away from the arm's base: with the end of tool, the number of a long lying thing like an eraser, or with the fingertips. to: how far out its middle shall get; without it, as far as possible.
    needs: not t['stands'] and not t['open'] and not t['tipped'] and not held and tool != n and (t['high'] or 10) <= 40 and (t['long'] or 25) <= 120 and 150 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 380 and t['x'] > 0 and -1.7 * t['x'] < t['y'] < 5 * t['x']
    gives: not held and not t['stands'] and (t['x'] ** 2 + t['y'] ** 2) ** 0.5 > (was['x'] ** 2 + was['y'] ** 2) ** 0.5 + 25
    why: A stiff long thing gripped flat lengthens the reach; pushed low behind its middle, slowly and straight outwards, a low thing slides ahead of the tool instead of tipping or turning.
    also: Perhaps clearing space near the base, handing things to a person opposite, sliding boxes against a wall, or shuffleboard; to= for a set distance, to=400 keeps it fetchable, tool=None for short pushes.
    fails: Round things roll on or back; blocked lanes, tool too near the base for the leaning hand. Beyond about 43 cm it can't be fetched back. Sign: place 'only reckoned', or hardly further out.
    '''
    import math
    t = dict(numbered(n))
    high, r, way = t.get('high') or 10, math.hypot(t['x'], t['y']), math.atan2(t['y'], t['x'])
    if t.get('stands') or t.get('open') or t.get('tipped') or high > 40 or tool == n:
        raise RuntimeError('it has to lie, be low, and not be open')
    at = lambda q, b=way: (q * math.cos(b), q * math.sin(b))
    size = lambda o: math.hypot(o.get('wide') or 25, o.get('long') or 25) / 2

    def half(o, d):
        w = o.get('wide') or 25
        if o.get('stands') or o.get('open'):
            return w / 2
        a = math.radians(o.get('turn') or 0) - d
        return abs(math.cos(a)) * (o.get('long') or w) / 2 + abs(math.sin(a)) * w / 2

    def clear(p, me, others, room=20):
        return all(math.hypot(o['x'] - p[0], o['y'] - p[1]) > size(o) + size(me) + room for o in others)

    def find(name, p, but):
        same = [k for k in list(desk.things) if k != but and numbered(k).get('name') == name and numbered(k).get('x') is not None]
        if not same:
            raise RuntimeError('it is not to be seen any more where it was put: look for it with see()')
        return min(same, key=lambda k: math.hypot(numbered(k)['x'] - p[0], numbered(k)['y'] - p[1]))

    own, across = half(t, way), half(t, way + math.pi / 2)
    e = dict(numbered(tool)) if tool is not None else None
    if e and (e.get('stands') or e.get('open') or (e.get('wide') or 25) > 50 or (e.get('long') or 0) < 1.2 * (e.get('wide') or 25)):
        raise RuntimeError('the tool has to lie, and be long and narrow enough for the jaws')
    if e and r - own - e['long'] / 2 - 12 < 135:
        print('no room for the tool behind it: the fingertips push it, and the tool can go on from there')
        e = tool = None
    reaches = own + (e['long'] / 2 if e else 0)  # from the fingertips to its middle
    back = reaches + (12 if e else 22)
    start = r - back
    # the hand keeps one tilt all the way, so that the tool stays flat
    fits = [(d, f) for d, near, f in ((60, 220, 425), (45, 175, 400), (30, 135, 370), (0, 94, 265)) if start >= near]
    if not fits:
        raise RuntimeError('there is no room behind it for the hand: it lies too near to the base')
    rest = [numbered(k) for k in list(desk.things) if k not in (n, tool)]
    rest = [o for o in rest if o.get('x') is not None and o.get('y') is not None]

    def lane(b, q, end):
        # how far out the fingertips can go from q on in that direction, short of what lies there
        if to is not None:
            end = min(end, to - reaches)
        if math.degrees(b) > 48:  # the arm must not go so far out there
            end = min(end, 365 - reaches - own)
        for o in rest:
            u, v = o['x'] * math.cos(b) + o['y'] * math.sin(b), abs(o['y'] * math.cos(b) - o['x'] * math.sin(b))
            if u > q - back and v < half(o, b + math.pi / 2) + across + 3:
                end = min(end, u - half(o, b) - own - 5 - reaches)
        return end

    tilt = fits[0][0]
    end = lane(way, r, fits[0][1])
    if end + reaches < r + 30:
        if to is not None and to < r + 30:
            raise RuntimeError('it lies about that far out already')
        # something lies behind it: carry it to the nearest free lane, and push it there
        q = max(225, min(280, r))
        ways = [(abs(d), way + math.radians(d), d) for d in range(-90, 91, 5) if d and -50 <= math.degrees(way) + d <= 47]
        ways = [w for w in ways if clear(at(q, w[1]), t, rest + ([e] if e else [])) and lane(w[1], q, 400) + reaches > max(r, q) + 50]
        if not ways:
            raise RuntimeError('it cannot be pushed noticeably further out: something lies in its way, and no lane beside it is free')
        _, b, d = min(ways)
        print('something lies behind it: it goes to a free lane first')
        put(n, at(q, b), turn=(t.get('turn') or 0) + d)
        return push_away(find(t.get('name'), at(q, b), tool), tool, to, speed)
    if e:
        b = math.atan2(e['y'], e['x'])
        off = abs(((e.get('turn') or 0) - math.degrees(b) + 90) % 180 - 90)
        # it has to point straight outwards in the jaws, and lie far enough out for the leaning hand
        if off > 8 or not clear((e['x'], e['y']), e, rest + [t], 10) or not 240 <= math.hypot(e['x'], e['y']) <= 290:
            spots = [(abs(d), at(q, way + math.radians(d)), way + math.radians(d)) for q in (260, 248) for d in range(-90, 91, 5) if -50 <= math.degrees(way) + d <= 80]
            spots = [s for s in spots if clear(s[1], e, rest + [t])]
            if not spots:
                raise RuntimeError('there is no bare place to turn the tool: clear one first')
            _, spot, b = min(spots)
            put(tool, spot, turn=math.degrees(b))
            tool = find(e.get('name'), spot, n)
        e = dict(numbered(tool))
        z, up, w, why = max(4, 0.45 * (e.get('high') or 15)), max(50, high + 35), 0, 'the jaws missed it'
        for tilt, f in fits:  # less leaning where the hand doesn't get behind it
            try:
                w = grip(tool, z=z, tilt=tilt, roll=-90) or 0
                end = min(end, f)
                break
            except Exception as no:
                why = no
                if tool not in desk.things:
                    break
        if w < 4 or end + reaches < r + 30:
            raise RuntimeError('the tool could not be taken: %s' % why)
        x, y = [sum(c) / 2 for c in zip(*fingertips())][:2]
        reach(x, y, up, tilt=tilt, roll=-90)
        z += 2
    else:  # two fingertips a little apart steer it better than one
        z, up = max(3, 0.4 * high), max(50, high + 35)
        jaws(min(40, across))
    for h in (up, high + 25, high + 15):  # near the base the hand doesn't get so high
        try:
            reach(*at(start), h, tilt=tilt, roll=-90)
            break
        except Exception:
            if h == high + 15:
                raise
    reach(*at(start), z, tilt=tilt, roll=-90)
    problem = 'the arm may not go far enough out there'
    while end + reaches >= r + 30:  # where it may not go that far, a little less
        try:
            parts = max(1, math.ceil((end - start) / 15))
            stroke([(*at(start + (end - start) * i / parts), z) for i in range(1, parts + 1)], tilt=tilt, roll=-90, speed=speed)
            problem = None
            break
        except Exception as no:
            problem = no
            end -= 15
    if e:
        lay(e['x'], e['y'], turn=e.get('turn') or 0)
    else:
        x, y = [sum(c) / 2 for c in zip(*fingertips())][:2]
        reach(*at(max(start, math.hypot(x, y) - 40)), up, tilt=min(tilt, 45), roll=-90)
    if problem is not None:
        raise RuntimeError('it could not be pushed out: %s' % problem)
    gone = end + reaches
    known = set(desk.things) - {n}
    old = desk.things.pop(n, None)  # its old place would be taken for it
    for look in (min(365, gone), min(330, r + 45)):  # what is round may have rolled back
        see(*at(look))
        new = []
        for k in list(desk.things):
            o = numbered(k)
            if k in known or o.get('x') is None:
                continue
            u, v = o['x'] * math.cos(way) + o['y'] * math.sin(way), abs(o['y'] * math.cos(way) - o['x'] * math.sin(way))
            if v < 80 and r - 40 < u < gone + 90:
                new.append((o.get('name') != t.get('name'), abs(u - gone) + v, k))
        if new:
            k = min(new)[2]
            if math.hypot(numbered(k)['x'], numbered(k)['y']) < r + 25:
                raise RuntimeError('it is hardly further out than before: it slipped off, or rolled back')
            return k
    if gone < 430 or old is None:
        raise RuntimeError('it was pushed, but is not to be seen out there: look with snap()')
    print('it is too far out to be seen from near: its place in the list is only reckoned, check it with snap()')
    old['x'], old['y'] = at(gone)
    desk.things[n] = old
    return n
