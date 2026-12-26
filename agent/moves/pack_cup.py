def pack_cup(*names, cup="clear plastic cup", at=None, high=72):
    "Puts everything of these names that lies on the desk into an open cup, in that order, so the last one ends up on top. Takes the nearest first and holds soft ones gently. at: the middle of the cup, mm, if it is known."
    c = np.array(at if at is not None else cup_at(cup, high), float)

    def lying(name):  # all of them outside the cup, each once, the nearest first. What others lie on looks smaller, and has to wait
        out = []
        for r, w in ((225, 28), (225, -8), (225, -40), (285, 12)):
            reach(*pol(r, w, 130))
            for o in outlines(name, wrist=True):
                if o["whole"] and (o.get("fits", True) or not o["alone"]) and 100 < np.hypot(o["x"], o["y"]) < 440 and np.hypot(*(c - (o["x"], o["y"]))) > 90 \
                        and all(np.hypot(o["x"] - p["x"], o["y"] - p["y"]) > 15 for p in out):
                    out.append(o)
        for o in outlines(name):  # and by the desk's camera what lies outside of that
            if all(np.hypot(o["x"] - q[0], o["y"] - q[1]) > d for q, d in [(c, 90), *[((p["x"], p["y"]), 25) for p in out]]):
                out.append(o)
        return sorted(out, key=lambda o: (not o.get("fits", True), np.hypot(o["x"], o["y"])))

    def fetch(o, others):
        held = lift_flat(o, others)
        reach(*c, 135, roll=0)
        if o.get("soft"):
            feel(*c, high - 40, roll=0)  # down until it lies on the others
        else:
            reach(*c, high + 14, roll=0)
        jaws(min(held + 12, 66))
        reach(*c, 135, roll=0)

    for name in names:
        seen, failed = lying(name), 0
        if not seen:
            print(f"I see no {name} outside the cup")
        while seen:
            for closer, o in [(closer, o) for closer in (False, True) for o in seen]:  # by the look from afar, and then by one from right behind it
                others = [n for n in seen if n is not o]
                try:
                    fetch(look_closer(name, o["x"], o["y"]) if closer else o, others)
                    seen = others or lying(name)  # one more look when all of them seem to be in
                    break
                except Exception as no:
                    print(no)
            else:
                failed += 1
                if failed > 2:
                    raise RuntimeError(f"I can't get hold of the last {len(seen)} {name}")
                try:
                    hook_in(seen[0]["x"], seen[0]["y"], 290, name)
                except Exception as no:  # it lies too near for that, or too far
                    print(no)
                seen = lying(name)
    print("none of that lies outside the cup any more")
