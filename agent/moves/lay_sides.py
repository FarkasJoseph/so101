def lay_sides(places, near=4, askew=5, tries=4):
    "Lays flat white things like dominoes, dots or not, exactly at places, [(x, y, turn), ...] in mm and deg, all in one picture of the wrist's camera from over their middle, and checks it."
    import math, itertools
    mx, my = (sum(p[i] for p in places) / len(places) for i in (0, 1))
    for go in range(tries):
        w = all_white(len(places), mx + 2, my + 12)
        if len(w) < len(places):
            raise RuntimeError("I see only " + str(len(w)) + " of them.")
        w = min(itertools.permutations(w, len(places)), key=lambda q: sum(math.hypot(o["x"] - p[0], o["y"] - p[1]) for o, p in zip(q, places)))
        bad = []
        for o, p in zip(w, places):
            off, bent = math.hypot(o["x"] - p[0], o["y"] - p[1]), abs((o["turn"] - p[2] + 90) % 180 - 90)
            print("side at", p[:2], ":", round(off), "mm and", round(bent), "deg off")
            if off > near or bent > askew:
                bad.append((o, p))
        if not bad:
            return
        if go == tries - 1:
            break
        while bad:
            def free(b):
                return min([math.hypot(c[0]["x"] - b[1][0], c[0]["y"] - b[1][1]) for c in bad if c is not b] + [99])
            b = max(bad, key=free)
            bad.remove(b)
            o, p = b
            carry(o["x"], o["y"], jaws_for(o["x"], o["y"], o["turn"]), 6, p[0], p[1], jaws_for(*p), 6)
    raise RuntimeError("Some still lie askew.")
