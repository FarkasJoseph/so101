def stands_at(places, name, flat):
    "Whether something of that name that was stood up at each of these places (mm) still stands, by the wrist's camera where it is now. If it has fallen, the desk is bare there or something lies across it. One behind another that stands can't be told from it. flat: what outlines() says of one that lies."
    seen = outlines(name, wrist=True)

    def across(o, p):
        a, (x, y) = np.radians(o["turn"]), np.subtract(p, (o["x"], o["y"]))
        return abs(x * np.cos(a) + y * np.sin(a)) < o["long"] / 2 + 5 and abs(y * np.cos(a) - x * np.sin(a)) < o["wide"] / 2 + 2

    def lies(o):
        "It looks as large as one that lies, or like a whole row that has fallen"
        return .8 < o["long"] / flat["long"] < 1.15 and .75 < o["wide"] / flat["wide"] < 1.2 or o["long"] > 1.7 * flat["long"]
    seen = [o for o in seen if o["long"] < 1.2 * flat["long"] or not any(across(o, (p["x"], p["y"])) for p in seen if p is not o)]  # else it is several that it also sees one by one
    lying = [o for o in seen if lies(o)] + [b for o in seen for b in o.get("beside", ()) if 42 < b["long"] < 85]
    behind = [np.multiply(p, 1 + 5 / np.hypot(*p)) for p in places]  # what stands hides the desk behind it, too
    return [there is False and not any(across(o, p) for o in lying) for there, p in zip(bare(behind), behind)]
