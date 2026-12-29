def stand_next(n, at=(345, 88), step=None, lean=0, tries=2):
    '''Stands lying thing number n on its end as the next one of a row towards the arm, like dominoes: at `at` if none of its name stands in that line yet, else `step` mm nearer. One fallen beside the row it first carries clear; if it falls, it tries again.
    needs: not t['stands'] and not t['open'] and not t['tipped'] and not held and 34 <= (t['long'] or 0) <= 110 and (t['wide'] or 25) <= 50 and 6 <= (t['high'] or 10) <= min(36, 1.25 * (t['wide'] or 25)) and 90 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 312 and t['x'] > (0.55 * -t['y'] if t['y'] < 0 else 0) and 285 <= (at[0] ** 2 + at[1] ** 2) ** 0.5 <= 370
    gives: not held and t['stands'] and (t['x'] ** 2 + t['y'] ** 2) ** 0.5 > 255 and abs(t['y'] * at[0] - t['x'] * at[1]) < 25 * (at[0] ** 2 + at[1] ** 2) ** 0.5
    why: Beside standing things a level hand has no room at a lying thing's end; gripped by its middle and carried clear first, it does. Stiff blocks with flat ends stay upright.
    also: Perhaps rebuilding a collapsed row piece by piece, small boxes or erasers as fence, targets or display; step= for wider spacing, at= for another line; inside until(), then topple().
    fails: Short, very thin or bulky things, crowding cups, far-out places; lean=-2 tipped a thin one outwards. Pressing or opening jaws beside the row felled it. Signs: 'jaws missed', 'once more'.
    '''
    import math
    t = dict(numbered(n))
    name, long, wide, high = t.get('name'), t.get('long') or 0, t.get('wide') or 25, t.get('high') or 10
    if t.get('stands') or t.get('open') or t.get('tipped'):
        raise RuntimeError('it has to lie, and not be open')
    if not 34 <= long <= 110 or wide > 50 or not 6 <= high <= min(36, 1.25 * wide):
        raise RuntimeError('it cannot be stood on its end: wrong size, or it lies on its narrow side')
    far = math.hypot(at[0], at[1])
    if not 285 <= far <= 370:
        raise RuntimeError('the row has to begin between 285 and 370 mm from the base')
    if step is None:  # near enough to hit the next one, with room for the hand's error
        step = max(high + 8, 0.37 * long)
    if step < high + 4:
        raise RuntimeError('so close together they would touch')

    def others():
        out = [(k, dict(numbered(k))) for k in list(desk.things) if k != n]
        return [(k, o) for k, o in out if o.get('x') is not None and o.get('y') is not None]

    def lying(*places):
        # the number of the one that lies nearest to any of these places
        found = []
        for k in list(desk.things):
            o = numbered(k)
            if o.get('name') == name and o.get('x') is not None and not o.get('stands') and not o.get('open'):
                found.append((min(math.hypot(o['x'] - a, o['y'] - b) for a, b in places), k))
        if not found or min(found)[0] > 90:
            raise RuntimeError('it is not to be seen there any more: look with see()')
        return min(found)[1]

    row = []  # those that stand in the line already, by how far out they are
    for k, o in others():
        if o.get('name') == name and o.get('stands'):
            along = (o['x'] * at[0] + o['y'] * at[1]) / far
            if abs(o['y'] * at[0] - o['x'] * at[1]) / far < 15 and 250 < along < far + 20:
                row.append((along, k))
    x, y = nearer(min(row)[1], step) if row else at
    if math.hypot(x, y) < 268:
        raise RuntimeError('the row is full: nearer to the base it cannot be stood up')
    gap = lambda px, py, o: math.hypot(o['x'] - px, o['y'] - py) - (o.get('wide') or 25) / 2
    up = lambda o: o.get('stands') or o.get('open')
    crowded = lambda k: any(up(o) and gap(numbered(k)['x'], numbered(k)['y'], o) < long / 2 + 12 for j, o in others() if j != k)

    def draw(n, to):
        # from behind it slides free of what stands beside it
        t = dict(numbered(n))
        r = math.hypot(t['x'], t['y'])
        pull(n, to)
        return lying((t['x'] * to / r, t['y'] * to / r))

    def clear(n):
        # by its end the hand would knock over what stands beside it: by its middle it is carried well away
        t, spots, rest = dict(numbered(n)), [], [(k, o) for k, o in others() if k != n]
        for r in range(190, 251, 10):
            for b in range(-45, 71, 5):
                px, py = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
                if math.hypot(px - t['x'], py - t['y']) < 50 or math.hypot(px - x, py - y) < long + 40:
                    continue
                if all(gap(px, py, o) > long / 2 + 60 if up(o) else math.hypot(o['x'] - px, o['y'] - py) > (max(o.get('long') or 25, o.get('wide') or 25) + long) / 2 + 20 for k, o in rest):
                    spots.append((math.hypot(px - t['x'], py - t['y']), px, py, b))
        if not spots:
            raise RuntimeError('there is no bare place to take it from: clear one first')
        _, px, py, b = min(spots)
        try:
            return fetch_near(n, to=(px, py), turn=b)
        except Exception as no:
            if hands.holding():
                raise
            print('%s: draws it nearer first' % no)
        n = lying((t['x'], t['y'])) if n not in desk.things else n
        n = draw(n, max(200, math.hypot(numbered(n)['x'], numbered(n)['y']) - long / 2 - 35))
        return fetch_near(n, to=(px, py), turn=b) if crowded(n) else n

    if math.hypot(t['x'], t['y']) > 290:  # so far out the leaning jaws often miss it
        try:
            n = draw(n, 240)
        except Exception as no:
            if n not in desk.things:
                raise
            print('%s: takes it where it lies' % no)
    if crowded(n):
        n = clear(n)
    elif math.hypot(t['x'], t['y']) < 125:  # too near to the base for stand()
        n = fetch_near(n)
    for again in range(max(1, int(tries))):
        was_at = numbered(n)['x'], numbered(n)['y']
        try:
            stand(n, x, y, lean=lean)
        except Exception as no:
            if again + 1 >= tries or hands.holding():
                raise
            print('%s: once more' % no)
            see(*was_at)
            see(x, y)
        there = []
        for k in list(desk.things):
            o = numbered(k)
            if o.get('name') == name and o.get('stands') and o.get('x') is not None and k not in [j for _, j in row]:
                there.append((math.hypot(o['x'] - x, o['y'] - y), k))
        if there and min(there)[0] < 30:
            return min(there)[1]
        n = lying(was_at, (x, y))
        if again + 1 < tries and crowded(n):
            n = clear(n)
    raise RuntimeError('it does not stand there: look with see()')
