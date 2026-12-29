def wipe_upright(n, path=None, rounds=1, press=2, lean=0, to=None, turn=0):
    '''Takes number n, like an eraser, stands it on its end and rubs that end over the desk along path, a list of (x, y) 275 to 370 mm out, never letting go; without path, in close lanes ahead. Then lays it down at to.
    needs: not t['stands'] and not t['open'] and not held and t['wide'] <= 50 and 40 <= t['long'] <= 110
    gives: not held and not t['stands'] and ((t['x'] - was['x']) ** 2 + (t['y'] - was['y']) ** 2) ** 0.5 > 25
    why: A stiff thing gripped upright by a level hand keeps its end flat; pressing 2 mm below touch, in small reach() steps, keeps contact, whereas stroke() lets the hand tilt.
    also: Scrubbing with a sponge, spreading or dabbing with a block, sweeping crumbs using path; rounds=3 for stubborn marks, lean for an edge, to= for putting it away afterwards.
    fails: Refuses things wide over 50, or not 40 to 110 long, crowded ground, paths outside 275 to 370 mm. Soft, slippery or top-heavy things may slip: jaws(0) reads under 3.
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
    if not 40 <= long <= 110:
        raise RuntimeError('it is too short or too long to be wiped with on its end')
    foot = math.hypot(wide, high) / 2
    own = math.hypot(long, wide) / 2
    others = []
    for k in list(desk.things):
        if k == n:
            continue
        o = numbered(k)
        if o.get('x') is None or o.get('y') is None:
            continue
        w = o.get('wide') or 25
        up = o.get('stands') or o.get('open')
        size = math.hypot(w, w if up else (o.get('long') or w)) / 2
        others.append((k, o['x'], o['y'], size, bool(up or (o.get('high') or 10) > 25)))

    def blocked(x, y):
        # the number of what the thing, or the level hand behind it, would touch there
        r = math.hypot(x, y)
        for k, ox, oy, size, tall in others:
            if math.hypot(ox - x, oy - y) < size + foot + 8:
                return k
            if tall:
                s = min(r, max(r - 120, (ox * x + oy * y) / r))
                if math.hypot(ox - x * s / r, oy - y * s / r) < size + 45:
                    return k
        return None

    if path is None:
        gap = min(17, max(10, 0.7 * high))
        count = math.ceil(51 / gap)
        xs = [330 - 51 * i / count for i in range(count + 1)]
        best, run = [], []
        for y in range(-15, 96, 10):
            if all(blocked(x, y) is None for x in xs):
                run = run + [y]
                if len(run) > len(best):
                    best = run
            else:
                run = []
        if len(best) < 5:
            raise RuntimeError('too much lies in front of the arm: lay it aside first')
        a, b = best[0], best[-1]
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
        parts = max(1, math.ceil(math.hypot(q[0] - p[0], q[1] - p[1]) / 20))
        for i in range(1, parts + 1):
            points.append((p[0] + (q[0] - p[0]) * i / parts, p[1] + (q[1] - p[1]) * i / parts))
    for x, y in points:
        if not 275 <= math.hypot(x, y) <= 370 or not -60 <= math.degrees(math.atan2(y, x)) <= 95:
            raise RuntimeError('the level hand cannot wipe at (%d, %d)' % (x, y))
        k = blocked(x, y)
        if k is not None:
            raise RuntimeError('number %s is in the way of the path: lay it aside first' % k)
    if to is None:
        spots = []
        for r in range(170, 251, 10):
            for b in range(-45, 71, 5):
                px, py = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
                if math.hypot(px - t['x'], py - t['y']) < 50:
                    continue
                if all(math.hypot(px - o[1], py - o[2]) > o[3] + own + 20 for o in others):
                    spots.append((math.hypot(px - points[-1][0], py - points[-1][1]), px, py))
        if not spots:
            raise RuntimeError('there is no bare place to lay it down afterwards: clear one first')
        to = min(spots)[1:]
    tx, ty = to[0], to[1]
    # stand() works from 285 mm out: begin there, still in line with the first point
    x0, y0 = points[0]
    r0 = math.hypot(x0, y0)
    far = min(365, max(290, r0))
    stand(n, x0 * far / r0, y0 * far / r0, lean=lean, careful=True)
    a, b = fingertips()[:2]
    z = (a[2] + b[2]) / 2 - press
    problem = None
    x, y = x0, y0
    # stroke() can't keep the hand level: small steps with reach() can
    for x, y in points:
        for more in (0, 1, 2, 3):
            try:
                reach(x, y, z + more, tilt=90 + lean)
                problem = None
                break
            except Exception as e:
                problem = e
        if problem is not None:
            break
    if (jaws(0) or 0) < 3:
        raise RuntimeError('it was lost on the way')
    try:
        reach(x, y, z + 40, tilt=90 + lean)
    except Exception as e:
        print(e)
    lay(tx, ty, turn)
    if problem is not None:
        raise RuntimeError('it could not be wiped with to the end: %s' % problem)
    there = [k for k in list(desk.things) if numbered(k).get('x') is not None and numbered(k).get('y') is not None]
    same = [k for k in there if numbered(k).get('name') == t.get('name')] or there
    return min(same, key=lambda k: math.hypot(numbered(k)['x'] - tx, numbered(k)['y'] - ty))
