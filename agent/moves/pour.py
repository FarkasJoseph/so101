def pour(n, x, y):
    "Takes the open thing number n by its far rim, empties it over the desk at about (x, y), straight ahead or on the arm's left, and stands it up again on bare desk at the arm's right. Looks at the end, so the list is right then."
    empty()
    if np.abs(hands.at() - hands.home).max() > 10:  # or the hand hides it from the camera above the desk
        see()
    t = numbered(n)
    at = pour_cup(t["name"], t["wide"], t["high"], deg=float(np.clip(bearing(x, y), -8, 42)), look=False)
    see()
    if n not in desk.things or np.hypot(desk.things[n]["x"] - at[0], desk.things[n]["y"] - at[1]) > 60:
        raise No(f"the {t['name']} isn't where I stood it. The list is right now", helps=lambda: None)
    if bearing(desk.things[n]["x"], desk.things[n]["y"]) > 0:  # on the left the arm's cable knocks it over during the work there
        def room(p):
            return min((np.hypot(o["x"] - p[0], o["y"] - p[1]) - max(o.get("long") or 0, o.get("wide") or 0) / 2 for k, o in desk.things.items() if k != n), default=999)
        spots = [(float(r * np.cos(np.radians(a))), float(r * np.sin(np.radians(a)))) for a in (-45, -38, -52, -30) for r in (190, 210, 175)]
        clear = [p for p in spots if room(p) > t["wide"] / 2 + 15]
        if not clear:
            print(f"the {t['name']} stays on the arm's left: there is no free place for it on the right")
            return
        try:
            put(n, clear[0])
        except No as no:
            if hands.holding():
                raise
            print(f"the {t['name']} stays on the arm's left: {no}")
        see()
