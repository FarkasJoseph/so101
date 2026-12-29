def draw_and_stand(n, x, y, near=235):
    '''Stands number n, a flat thing that lies far out or overlaps others, like a fallen domino, on its end at (x, y): first draws it free towards the arm, to about `near` mm from the base, then stands it up. For rows: farthest place first.
    needs: not t['stands'] and not t['open'] and not held and (t['wide'] or 25) <= 60 and 40 <= (t['long'] or 0) <= 110 and (t['high'] or 10) <= 1.05 * (t['wide'] or 25) and 130 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 440 and 285 <= (x ** 2 + y ** 2) ** 0.5 <= 372
    gives: not held and t['stands'] and ((t['x'] - x) ** 2 + (t['y'] - y) ** 2) ** 0.5 < 30
    why: Light pressure of closed fingertips makes a low, flat thing slide by friction, not tip; nearer in, the hand can tilt steeply enough to grip and upend it, clear of neighbours.
    also: Perhaps books, boxes or tiles stood in rows, farthest first; unpiling overlapping flat things; near=280 when space by the base is crowded; its drawing part alone to fetch things beyond grip.
    fails: Tall-for-width things tip, slippery or heavy ones stay put, upright neighbours block the way. Signs: height near width, 'not drawn nearer' printed, or number missing afterwards: look again with see().
    '''
    import math
    t = dict(numbered(n))
    if t.get('stands') or t.get('open'):
        raise RuntimeError('it has to lie, and not be open')
    wide = t.get('wide') or 25
    long = t.get('long') or wide
    high = t.get('high') or 10
    if wide > 60:
        raise RuntimeError('it is too wide for the jaws')
    if not 40 <= long <= 110:
        raise RuntimeError('it is too short or too long to be stood on its end')
    if high > 1.05 * wide:
        raise RuntimeError('it lies on its narrow side: lay it flat first')
    if not 285 <= math.hypot(x, y) <= 372:
        raise RuntimeError('it can be stood up between 285 and 372 mm from the base')
    if not 220 <= near <= 280:
        raise RuntimeError('near has to be between 220 and 280 mm')
    own = math.hypot(long, wide) / 2

    def rest():
        out = []
        for k in list(desk.things):
            o = numbered(k)
            if k == n or o.get('x') is None or o.get('y') is None:
                continue
            w = o.get('wide') or 25
            up = bool(o.get('stands') or o.get('open'))
            size = math.hypot(w, w if up else (o.get('long') or w)) / 2
            out.append((k, o['x'], o['y'], size, up or (o.get('high') or 10) > 40, up, o))
        return out

    for k, ox, oy, size, tall, up, o in rest():
        if up and math.hypot(ox - x, oy - y) < 13:
            raise RuntimeError('number %s stands at that place already' % k)

    def lean(r):
        # the further out, the more level the hand has to be
        return max(30, min(70, 60 + (r - 374) * (0.2 if r > 374 else 0.5)))

    def half(o, way):
        w = o.get('wide') or 25
        if o.get('stands') or o.get('open'):
            return w / 2
        a = math.radians(o.get('turn') or 0) - way
        return abs(math.cos(a)) * (o.get('long') or w) / 2 + abs(math.sin(a)) * w / 2

    def free_way(gx, gy):
        # whether neither it nor the hand touches anything new on the way there
        others = rest()
        for i in range(11):
            px, py = t['x'] + (gx - t['x']) * i / 10, t['y'] + (gy - t['y']) * i / 10
            pr, pw = math.hypot(px, py), math.atan2(py, px)
            for k, ox, oy, size, tall, up, o in others:
                apart, d = math.hypot(ox - px, oy - py), math.atan2(oy - py, ox - px)
                if apart < math.hypot(ox - t['x'], oy - t['y']) - 1 and apart < half(o, d) + half(t, d) + 3:
                    return False
                if tall:
                    u = ox * math.cos(pw) + oy * math.sin(pw)
                    v = abs(oy * math.cos(pw) - ox * math.sin(pw))
                    if pr - 130 < u < pr + 20 and v < half(o, pw + math.pi / 2) + 45:
                        return False
        return True

    def draw():
        # presses the closed fingertips on it and draws it in. Returns its number then
        r, way = math.hypot(t['x'], t['y']), math.atan2(t['y'], t['x'])
        ahead = half(t, way)
        press = min(r - (min(8, 0.3 * ahead) if ahead > 15 else 0), 428)
        if r - press > ahead - 4:
            raise RuntimeError('it lies too far out even for the fingertips')
        goal = None
        for off in sorted(range(-40, 41, 5), key=abs):
            b = math.degrees(way) + off
            if off and not -55 <= b <= 90:
                continue
            gx, gy = near * math.cos(math.radians(b)), near * math.sin(math.radians(b))
            if free_way(gx, gy):
                goal = gx, gy
                break
        if goal is None:
            raise RuntimeError('something lies in its way to the arm')
        gx, gy = goal
        known = {o[0] for o in rest()}
        px, py = press * math.cos(way), press * math.sin(way)
        number = n
        for again in range(2):
            jaws(0)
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
                parts = max(1, math.ceil(math.hypot(gx - px, gy - py) / 25))
                for i in range(1, parts + 1):
                    qx, qy = px + (gx - t['x']) * i / parts, py + (gy - t['y']) * i / parts
                    reach(qx, qy, low, tilt=lean(math.hypot(qx, qy)), roll=-90)
                    ax, ay = qx, qy
            except Exception as e:
                print(e)
            # up and back towards the arm, so that it isn't pushed out again
            at = math.hypot(ax, ay)
            up = max(190, at - 25)
            reach(ax * up / at, ay * up / at, high + 50, tilt=min(45, lean(up)), roll=-90)
            see(gx, gy)
            new = []
            for k in list(desk.things):
                o = numbered(k)
                if k in known or o.get('x') is None or o.get('y') is None or o.get('stands') or o.get('open'):
                    continue
                far = math.hypot(o['x'] - gx, o['y'] - gy)
                if min(far, math.hypot(o['x'] - t['x'], o['y'] - t['y'])) < 80:
                    new.append((o.get('name') != t.get('name'), far, k))
            if not new:
                raise RuntimeError('it is not to be seen where it was drawn: look for it with see()')
            number = min(new)[2]
            o = numbered(number)
            if math.hypot(o['x'], o['y']) < r - 20:
                break
            if math.hypot(o['x'] - t['x'], o['y'] - t['y']) > 8:  # it slid elsewhere: that is for stand() then
                break
        return number

    far = math.hypot(t['x'], t['y'])
    crowded = any(math.hypot(ox - t['x'], oy - t['y']) < own + size + 5 for k, ox, oy, size, tall, up, o in rest())
    # what is high for its width would tip under the fingertips
    flat = high <= 40 and (high <= 0.75 * min(wide, long) or long >= 50 and high < 0.95 * wide)
    if flat and far > near + 20 and (crowded or far > 300):
        try:
            new = draw()
            if new != n:  # its old place may still be in the list, and would be taken for a thing
                desk.things.pop(n, None)
            n = new
        except Exception as e:
            if n not in desk.things:
                raise
            print('not drawn nearer: %s' % e)
    stand(n, x, y)
    there = []
    for k in list(desk.things):
        o = numbered(k)
        if o.get('stands') and o.get('x') is not None and o.get('y') is not None:
            off = math.hypot(o['x'] - x, o['y'] - y)
            if off < 30:
                there.append((k != n, o.get('name') != t.get('name'), off, k))
    if not there:
        raise RuntimeError('it is not to be seen standing there: look with see()')
    return min(there)[3]
