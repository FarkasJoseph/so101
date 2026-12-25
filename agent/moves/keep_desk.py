def keep_desk(*names, minutes=5):
    "Remembers where these things lie now, and which way round, and for so many minutes puts back whatever somebody moves, or takes away and brings back."
    facts = []
    for name in names:
        o = outline(name)
        roll = (o["turn"] - np.degrees(np.arctan2(o["y"], o["x"])) + 200) % 180 - 110  # the wrist's, to lay it down like that
        facts.append((name, "at", find(name)[0], o["turn"] if roll < 35 or o["same"] < 180 else None))  # it can't turn everywhere: then only the place counts
    job(*facts, keep=minutes)
