def wipe(n, path=None, rounds=1, speed=60, roll=-90):
    '''Takes number n, like an eraser or a sponge, and rubs it over the bare desk along path, a list of (x, y); without one, side to side in lanes in front of the arm. Lays it down where the path ends.
    needs: not t['stands'] and not t['open'] and t['wide'] <= 50
    gives: not held and not t['stands'] and ((t['x'] - was['x']) ** 2 + (t['y'] - was['y']) ** 2) ** 0.5 > 25
    why: A lying, graspable thing held firmly keeps its underside on the surface; feeling for contact first, then stroking at that height, gives steady light rubbing without jamming or losing grip.
    also: Maybe dusting, polishing, spreading a spill with a cloth pad, sweeping crumbs along a custom path, rubbing out marks with rounds=3 and lower speed, or scouting whether a lane is free.
    fails: Things too wide, standing or open; neighbours near the path; points out of reach. Tall or slippery things may tilt or slip: watch jaw width shrinking. Rubbing itself is never verified.
    '''
    import math
    t = dict(numbered(n))
    if t.get('stands') or t.get('open'):
        raise RuntimeError('it has to lie, and not be open')
    wide = t.get('wide') or 25
    long = t.get('long') or wide
    high = t.get('high') or 15
    if wide > 50:
        raise RuntimeError('it is too wide for the jaws')
    own = math.hypot(long, wide) / 2
    others = []
    for k in list(desk.things):
        if k != n:
            o = numbered(k)
            if o.get('x') is None or o.get('y') is None:
                continue
            w = o.get('wide') or 25
            size = math.hypot(w, w if o.get('stands') else (o.get('long') or w)) / 2
            others.append((k, o['x'], o['y'], size + own + 10))
    if path is None:
        step = max(15, 0.7 * long)
        xs = [150]
        while xs[-1] + step <= 230:
            xs.append(xs[-1] + step)
        lo, hi = -70, 80
        for k, ox, oy, need in others:
            dx = max(xs[0] - ox, 0, ox - xs[-1])
            if dx < need:
                room = math.sqrt(need ** 2 - dx ** 2) + 1
                if oy > 0:
                    hi = min(hi, oy - room)
                else:
                    lo = max(lo, oy + room)
        if hi - lo < 50:
            raise RuntimeError('too much lies in front of the arm: lay it aside first')
        end, a = (lo, hi) if abs(t['y'] - lo) > abs(t['y'] - hi) else (hi, lo)
        if len(xs) % 2 == 0:
            a = end
        b = lo + hi - a
        path = []
        for x in xs:
            path += [(x, a), (x, b)]
            a, b = b, a
    path = [(p[0], p[1]) for p in path]
    if len(path) < 2:
        raise RuntimeError('the path needs two points at least')
    whole = list(path)
    for i in range(1, int(rounds)):
        whole += (path[::-1] if i % 2 else path)[1:]
    points = [whole[0]]
    for p, q in zip(whole, whole[1:]):
        parts = max(1, math.ceil(math.hypot(q[0] - p[0], q[1] - p[1]) / 80))
        for i in range(1, parts + 1):
            points.append((p[0] + (q[0] - p[0]) * i / parts, p[1] + (q[1] - p[1]) * i / parts))
    for x, y in points:
        if not 120 <= math.hypot(x, y) <= 310 or not -60 <= math.degrees(math.atan2(y, x)) <= 100:
            raise RuntimeError('the hand cannot wipe at (%d, %d)' % (x, y))
    for p, q in zip(points, points[1:]):
        dx, dy = q[0] - p[0], q[1] - p[1]
        length = dx * dx + dy * dy
        for k, ox, oy, need in others:
            s = 0 if length == 0 else min(1, max(0, ((ox - p[0]) * dx + (oy - p[1]) * dy) / length))
            if math.hypot(p[0] + s * dx - ox, p[1] + s * dy - oy) < need:
                raise RuntimeError('number %s lies in the way of the path: lay it aside first' % k)
    hold(n)
    x0, y0 = points[0]
    x1, y1 = points[-1]
    up = min(75, max(45, high + 25))
    reach(x0, y0, up, roll=roll)
    problem = None
    low = 0
    for low in (0, 1, 2, 3, 4):
        try:
            feel(x0, y0, low)
            problem = None
            break
        except Exception as e:
            problem = e
    if problem is None:
        tips = fingertips()
        z = max(low, (tips[0][2] + tips[1][2]) / 2 - 1)
        for more in (0, 1, 2, 3):
            try:
                stroke([(x, y, z + more) for x, y in points], speed=speed)
                problem = None
                break
            except Exception as e:
                problem = e
    if problem is not None:
        reach(x0, y0, up, roll=roll)
        lay(t['x'], t['y'], t.get('turn') or 0)
        raise RuntimeError('it could not be wiped with: %s' % problem)
    if jaws(0) < 3:
        raise RuntimeError('it was lost on the way')
    reach(x1, y1, up, roll=roll)
    turn = math.degrees(math.atan2(y1, x1)) + roll + 90
    lay(x1, y1, (turn + 90) % 180 - 90)
    there = [k for k in list(desk.things) if numbered(k).get('x') is not None and numbered(k).get('y') is not None]
    same = [k for k in there if numbered(k).get('name') == t.get('name')] or there
    return min(same, key=lambda k: math.hypot(numbered(k)['x'] - x1, numbered(k)['y'] - y1))
