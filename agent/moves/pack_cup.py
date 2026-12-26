def pack_cup(*names, cup="clear plastic cup", at=None, high=72):
    "Puts everything of these names that lies on the desk into an open cup, in that order, so the last one ends up on top. Takes the nearest first and holds soft ones gently. at: the middle of the cup, mm, if it is known."
    c = np.array(at if at is not None else cup_at(cup, high), float)

    def lying(name):  # all of them outside the cup, each once, the nearest first. What others lie on looks smaller, and has to wait
        jaws(40)
        out = []
        for r, w in ((225, 28), (225, -8), (225, -40), (285, 12)):
            reach(*pol(r, w, 130))
            for o in outlines(name, wrist=True):
                if o["whole"] and (o.get("fits", True) or not o["alone"]) and 100 < np.hypot(o["x"], o["y"]) < 440 and np.hypot(*(c - (o["x"], o["y"]))) > 80 \
                        and all(np.hypot(o["x"] - p["x"], o["y"] - p["y"]) > 15 for p in out):
                    out.append(o)
        return sorted(out, key=lambda o: (not o.get("fits", True), np.hypot(o["x"], o["y"])))

    for name in names:
        seen, failed = lying(name), 0
        while seen:
            for o in seen:
                others = [n for n in seen if n is not o]
                try:
                    held = lift_flat(o, others)
                    break
                except RuntimeError as no:
                    print(no)
                try:  # once more by a look from right behind it
                    held = lift_flat(look_closer(name, o["x"], o["y"]), others)
                    break
                except RuntimeError as no:
                    print(no)
            else:
                failed += 1
                if failed > 2:
                    raise RuntimeError(f"I can't get hold of the last {len(seen)} {name}")
                if np.hypot(o["x"], o["y"]) > 310:
                    hook_in(o["x"], o["y"], 290, name)
                seen = lying(name)
                continue
            reach(*c, 135, roll=0)
            if o.get("soft"):
                feel(*c, high - 40, roll=0)  # down until it lies on the others
            else:
                reach(*c, high + 14, roll=0)
            jaws(min(held + 12, 66))
            reach(*c, 135, roll=0)
            seen = others or lying(name)  # one look when all of them seem to be in
    print("none of that lies outside the cup any more")
