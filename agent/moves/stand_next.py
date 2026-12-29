def stand_next(n, at=(345, 88), step=None):
    '''Stands lying thing number n on its end as the next one of a row towards the arm, like dominoes to be knocked over: at `at` if none of its name stands in that line yet, else `step` mm nearer than the last. For all: until(lambda: those('domino')[::-1], stand_next).
    needs: not t['stands'] and not t['open'] and not t['tipped'] and not held and 30 <= (t['long'] or 0) <= 110 and (t['wide'] or 25) <= 55 and 6 <= (t['high'] or 10) <= 1.05 * (t['wide'] or 25) and 90 <= (t['x'] ** 2 + t['y'] ** 2) ** 0.5 <= 312 and t['x'] > (0.55 * -t['y'] if t['y'] < 0 else 0) and 285 <= (at[0] ** 2 + at[1] ** 2) ** 0.5 <= 370
    gives: not held and t['stands'] and (t['x'] ** 2 + t['y'] ** 2) ** 0.5 > 255 and abs(t['y'] * at[0] - t['x'] * at[1]) < 25 * (at[0] ** 2 + at[1] ** 2) ** 0.5
    why: Each place is measured from where the last one really stands, so errors don't add up; a stiff block with a flat end, gripped across its narrow side, stays upright when released.
    also: Perhaps small boxes, erasers or blocks as a fence, targets or display; larger step= for separate standing pieces, at= for another line; inside until() for whole rows, then topple().
    fails: Things under 6 mm thick slip from the jaws or get shoved away; under 30 mm long is refused. Row full near the base. Signs: jaws close empty, thing slides outwards.
    '''
    import math
    t = dict(numbered(n))
    name, long, wide, high = t.get('name'), t.get('long') or 0, t.get('wide') or 25, t.get('high') or 10
    if t.get('stands') or t.get('open') or t.get('tipped'):
        raise RuntimeError('it has to lie, and not be open')
    if not 30 <= long <= 110 or wide > 55 or high > 1.05 * wide:
        raise RuntimeError('it cannot be stood on its end: wrong size, or it lies on its narrow side')
    if high < 6:
        raise RuntimeError('it is too thin: the jaws slip off it, and it would hardly stand')
    far = math.hypot(at[0], at[1])
    if not 285 <= far <= 370:
        raise RuntimeError('the row has to begin between 285 and 370 mm from the base')
    if step is None:  # near enough to hit the next one, with room for the hand's error
        step = max(high + 8, 0.37 * long)
    if step < high + 4:
        raise RuntimeError('so close together they would touch')
    # those that stand in the line already, by how far out they are
    row = []
    for k in list(desk.things):
        o = numbered(k)
        if k == n or o.get('name') != name or not o.get('stands') or o.get('x') is None:
            continue
        along = (o['x'] * at[0] + o['y'] * at[1]) / far
        if abs(o['y'] * at[0] - o['x'] * at[1]) / far < 15 and 250 < along < far + 20:
            row.append((along, k))
    x, y = nearer(min(row)[1], step) if row else at
    if math.hypot(x, y) < 268:
        raise RuntimeError('the row is full: nearer to the base it cannot be stood up')
    if math.hypot(t['x'], t['y']) < 125:  # too near to the base for stand(): first out to a bare place
        n = fetch_near(n)
    stand(n, x, y)
    there = []
    for k in list(desk.things):
        o = numbered(k)
        if o.get('name') == name and o.get('stands') and o.get('x') is not None:
            there.append((math.hypot(o['x'] - x, o['y'] - y), k))
    if not there or min(there)[0] > 30:
        raise RuntimeError('it is not to be seen standing there: look with see()')
    return min(there)[1]
