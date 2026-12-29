def drag_in(n, to=None, tries=3):
    '''Draws number n, a flat thing that lies too far out to be gripped or pulled from behind, nearer to the arm, to about `to` mm from the base: pinches its near end between tilted fingers, or presses the closed fingertips on it.
    needs: not t['stands'] and not t['open'] and not held and (t['high'] or 10) <= 40 and ((t['high'] or 10) <= 0.75 * min(t['wide'] or 25, t['long'] or 25) or (t['long'] or 25) >= 50) and (to + 20 if to else 260) < (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 460
    gives: not held and not t['stands'] and (t['x'] ** 2 + t['y'] ** 2) ** 0.5 < (was['x'] ** 2 + was['y'] ** 2) ** 0.5 - 20
    why: Fingertips grip a low, flat thing's top better than the desk grips its underside, so it slides along; far out, where pressing slips, pinching a narrow end pulls it positively.
    also: First step before gripping, stacking or handing over: fetch cards, thin books, cloths or lids; to=250 for close work, larger to for just clearing a far edge; perhaps on a low platform.
    fails: Slick, heavy or domed tops slide under the tips; tall narrow ones tip. Pinching fails if wide, turned sideways or crowded by neighbours. Warning: hardly moved after the first try, or jaws close empty.
    '''
    import math
    t = dict(numbered(n))
    if t.get('stands') or t.get('open'):
        raise RuntimeError('it has to lie, and not be open')
    first = math.hypot(t['x'], t['y'])
    if to is None:  # some way nearer; less far if something lies there
        want = max(225, min(350, first - 50))
        radii = [want]
        while radii[-1] + 10 <= min(first - 35, 370):
            radii.append(radii[-1] + 10)
    else:
        want, radii = to, [to]
    if not 220 <= want <= 400:
        raise RuntimeError('it can be dragged to between 220 and 400 mm from the base')
    tall = t.get('high') or 10
    if tall > 40 or tall > 0.75 * min(t.get('wide') or 25, t.get('long') or 25) and (t.get('long') or 25) < 50:
        raise RuntimeError('it is too high for its size to be pressed on: it would tip or slip away')
    if first < want + 20:
        raise RuntimeError('it lies that near already')

    def lean(r):
        # the further out, the more level the hand has to be
        return max(30, min(70, 60 + (r - 374) * (0.2 if r > 374 else 0.5)))

    def half(o, way):
        # how far it reaches from its middle in that direction
        w = o.get('wide') or 25
        l = o.get('long') or w
        if o.get('stands') or o.get('open'):
            return w / 2
        a = math.radians(o.get('turn') or 0) - way
        return abs(math.cos(a)) * l / 2 + abs(math.sin(a)) * w / 2

    def blocked(o, gx, gy):
        # the number of what it, or the hand, would touch on the way there
        for i in range(11):
            px, py = o['x'] + (gx - o['x']) * i / 10, o['y'] + (gy - o['y']) * i / 10
            pr, pw = math.hypot(px, py), math.atan2(py, px)
            for k in list(desk.things):
                q = numbered(k)
                if k == n or q.get('x') is None or q.get('y') is None:
                    continue
                dx, dy = q['x'] - px, q['y'] - py
                apart, d = math.hypot(dx, dy), math.atan2(dy, dx)
                before = math.hypot(q['x'] - o['x'], q['y'] - o['y'])
                if apart < before - 1 and apart < half(q, d) + half(o, d) + 3:
                    return k
                if q.get('stands') or q.get('open') or (q.get('high') or 10) > 40:
                    u = q['x'] * math.cos(pw) + q['y'] * math.sin(pw)
                    v = abs(q['y'] * math.cos(pw) - q['x'] * math.sin(pw))
                    if pr - 130 < u < pr + 20 and v < half(q, pw + math.pi / 2) + 45:
                        return k
        return None

    def goal(o):
        r, way = math.hypot(o['x'], o['y']), math.atan2(o['y'], o['x'])
        if not -60 <= math.degrees(way) <= (54 if r > 365 else 95):
            raise RuntimeError('the arm must not go that far out there')
        goals = []
        for g in radii:
            for off in range(-40, 41, 5):
                b = math.degrees(way) + off
                if off and not -55 <= b <= (50 if g > 350 else 90):
                    continue
                goals.append((abs(off) + 0.5 * (g - want), g * math.cos(math.radians(b)), g * math.sin(math.radians(b))))
        by = None
        for _, gx, gy in sorted(goals):
            k = blocked(o, gx, gy)
            if k is None:
                return gx, gy
            by = k if by is None else by
        raise RuntimeError('number %s lies in its way: that has to go first' % by)

    def plan(o):
        r, way = math.hypot(o['x'], o['y']), math.atan2(o['y'], o['x'])
        ahead = half(o, way)
        # a little nearer than its middle if it is long, and no further out than the tips get
        press = min(r - (min(8, 0.3 * ahead) if ahead > 15 else 0), 428)
        gx, gy = goal(o)
        if r - press > ahead - 4:
            raise RuntimeError('it lies too far out even for the fingertips: somebody has to push it nearer')
        return press * math.cos(way), press * math.sin(way), gx, gy

    def found(known, gx, gy, ox, oy):
        # its number after a look, or None
        new = []
        for k in list(desk.things):
            o = numbered(k)
            if k in known or o.get('x') is None or o.get('y') is None or o.get('stands') or o.get('open'):
                continue
            far = math.hypot(o['x'] - gx, o['y'] - gy)
            if min(far, math.hypot(o['x'] - ox, o['y'] - oy)) < 80:
                new.append((o.get('name') != t.get('name'), far, k))
        return min(new)[2] if new else None

    def ends(o):
        # where the fingers can go down on both sides of it, the furthest in first, and how wide it is there
        r, way = math.hypot(o['x'], o['y']), math.atan2(o['y'], o['x'])
        w = o.get('wide') or 25
        l = o.get('long') or w
        a = math.radians(o.get('turn') or 0)
        if w > l:
            w, l, a = l, w, a + math.pi / 2
        if math.cos(a - way) < 0:
            a += math.pi
        if abs(math.sin(a - way)) > 0.42:
            raise RuntimeError('its end does not point to the arm, so it cannot be pinched')
        side = w / max(0.9, abs(math.cos(a - way)))
        if side + 22 > 85:
            raise RuntimeError('it is too wide to be pinched')
        spots, s = [], 0
        while s <= max(0, l / 2 - 6):
            px, py = o['x'] - s * math.cos(a), o['y'] - s * math.sin(a)
            if math.hypot(px, py) <= 442:
                spots.append((px, py))
            s += 6
        if not spots:
            raise RuntimeError('its near end lies too far out')
        for k in list(desk.things):  # room for a finger on either side
            q = numbered(k)
            if k == n or q.get('x') is None or q.get('y') is None:
                continue
            px, py = spots[0]
            dx, dy = q['x'] - px, q['y'] - py
            u, v = dx * math.cos(way) + dy * math.sin(way), abs(dy * math.cos(way) - dx * math.sin(way))
            if abs(u) < half(q, way) + 10 and v < half(q, way + math.pi / 2) + side / 2 + 20:
                raise RuntimeError('number %s lies too close beside it' % k)
        return spots, side

    def pinch():
        # takes its near end between the fingers and draws it in over the desk. Returns its number then
        gx, gy = goal(t)
        spots, side = ends(t)
        high = t.get('high') or 10
        z = min(20, max(4, 0.6 * high))
        known = set(desk.things) - {n}
        r, way = math.hypot(t['x'], t['y']), math.atan2(t['y'], t['x'])
        jaws(side + 22)
        at = why = None
        for px, py in spots:
            p = math.hypot(px, py)
            f = (p - 30) / p
            try:
                reach(px * f, py * f, high + 35, tilt=min(60, lean(p - 30)), roll=-90)
                reach(px, py, z, tilt=min(60, lean(p)), roll=-90)
                at = p, math.atan2(py, px)
                break
            except Exception as e:
                why = e
        if at is None:
            raise RuntimeError('the fingers do not get to its near end: %s' % why)
        w = jaws(0) or 0
        p, b = at
        problem = None
        if w >= 0.5 * side:
            p1 = max(185, math.hypot(gx, gy) - (r - p))
            b1 = b + math.atan2(gy, gx) - way
            parts = max(1, math.ceil(math.hypot(p1 - p, p * (b1 - b)) / 40))
            try:
                for i in range(1, parts + 1):
                    q, c = at[0] + (p1 - at[0]) * i / parts, at[1] + (b1 - at[1]) * i / parts
                    reach(q * math.cos(c), q * math.sin(c), z + 4, tilt=min(60, lean(q)), roll=-90)
                    p, b = q, c
            except Exception as e:
                problem = e
        else:
            problem = 'the jaws closed beside it'
        jaws(side + 22)
        up = max(170, p - 20)
        reach(up * math.cos(b), up * math.sin(b), high + 60, tilt=min(45, lean(up)), roll=-90)
        see(gx, gy)
        k = found(known, gx, gy, t['x'], t['y'])
        if k is None:
            raise RuntimeError('it is not to be seen where it was drawn: look for it with see()')
        if k != n:
            desk.things.pop(n, None)
        return k, problem

    pinched = False
    try:
        plan(t)
        pressable = None
    except RuntimeError as e:
        pressable = e
    if first > 400 or pressable:  # so far out pressing on it mostly slides over it
        try:
            ends(t)
            pinched = True
        except RuntimeError as e:
            if pressable:
                raise RuntimeError('%s; %s' % (pressable, e))
    if pinched:
        n, why = pinch()
        t = dict(numbered(n))
        if math.hypot(t['x'], t['y']) < first - 25:
            return n
        if pressable:
            raise RuntimeError('it could not be drawn nearer: %s' % (why or 'it slipped out of the fingers'))
    problem = 'the fingertips slid over it'
    for again in range(max(1, int(tries))):
        px, py, gx, gy = plan(t)
        ox, oy = t['x'], t['y']
        press = math.hypot(px, py)
        high = t.get('high') or 10
        jaws(0)
        # straight down on it: coming from the near side the tips would push it away. Only far out they can't
        for back in ((0, 30) if press <= 400 else (30,)):
            try:
                f = (press - back) / press
                reach(px * f, py * f, high + 45, tilt=min(60, lean(press - back)), roll=-90)
                break
            except Exception:
                if back:
                    raise
        down = high + 3 - 2 * again
        low = max(3, down - 2)
        ax, ay = px, py
        try:
            reach(px, py, max(3, down), tilt=lean(press), roll=-90)
            parts = max(1, math.ceil(math.hypot(gx - ox, gy - oy) / 25))
            for i in range(1, parts + 1):
                qx, qy = px + (gx - ox) * i / parts, py + (gy - oy) * i / parts
                reach(qx, qy, low, tilt=lean(math.hypot(qx, qy)), roll=-90)
                ax, ay = qx, qy
        except Exception as e:
            problem = e
        # up and back towards the arm, so that it isn't pushed out again
        at = math.hypot(ax, ay)
        up = max(190, at - 25)
        reach(ax * up / at, ay * up / at, high + 50, tilt=min(45, lean(up)), roll=-90)
        known = set(desk.things) - {n}
        see(gx, gy)
        k = found(known, gx, gy, ox, oy)
        if k is None:
            raise RuntimeError('it is not to be seen where it was dragged: look for it with see()')
        n = k
        t = dict(numbered(n))
        now = math.hypot(t['x'], t['y'])
        if now < first - 25 and now < math.hypot(gx, gy) + 20:
            return n
        if now < want + 8:
            break
    if math.hypot(t['x'], t['y']) < first - 25:
        print('it came nearer, but not all the way')
        return n
    if not pinched:
        try:
            n, why = pinch()
        except RuntimeError as e:
            raise RuntimeError('it could not be dragged nearer: %s; %s' % (problem, e))
        t = dict(numbered(n))
        if math.hypot(t['x'], t['y']) < first - 25:
            return n
        problem = why or problem
    raise RuntimeError('it could not be dragged nearer: %s' % problem)
