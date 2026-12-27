def pack_cup(*names, cup="clear plastic cup", at=None, high=72):
    "Puts everything of these names that lies on the desk into an open cup, in that order, so the last one ends up on top. In a heap it takes what lies on top first, looks at that place again after each, and holds soft ones gently. at: the middle of the cup, mm, if it is known."
    c = np.array(at if at is not None else cup_at(cup, high), float)
    apart = lambda o, p: np.hypot(o["x"] - p["x"], o["y"] - p["y"])

    def above():
        "How high over the cup's middle the hand gets, mm: far out it is less"
        for z in (135, 120, 105):
            try:
                reach(*c, z, roll=0)
                return z
            except Exception as no:
                why = no
        raise why

    try:
        over = above()
    except Exception as no:
        print(f"{no}, so I pull the cup nearer")
        pull_cup(*c, 210, high)
        c = cup_at(cup, high)
        over = above()

    def in_cup(o, wrist=False):
        "What is in there lies up to 5 cm over the desk, so it seems to be further from the camera than it is"
        away, (x, y) = mm(pixel(*c, 50, wrist), wrist=wrist) - c, (o["x"], o["y"]) - c
        far, more = np.hypot(*away), 45 if wrist else 32
        return -more < (x * away[0] + y * away[1]) / far < far + more and abs(x * away[1] - y * away[0]) / far < more

    def follow():
        "The cup slides when a finger or a domino knocks against it"
        nonlocal c
        now = ring(*c, high=high)
        if now and np.hypot(*(c - now)) > 5:
            print(f"the cup has moved by {np.hypot(*(c - now)):.0f} mm")
            c = np.array(now)

    def looks(names, *views):
        "All of these names outside the cup that the wrist's camera sees from there, each once. First the nearest that nothing hides, then of the others the one that shows most: it lies on top"
        every, out = {name: [] for name in names}, {}
        around.clear()
        for r, w in views:
            reach(*pol(r, w, 130))
            follow()
            for name in names:
                whole = [o for o in outlines(name, wrist=True) if o["whole"]]
                around.extend(o for o in whole if o["fits"])
                every[name] += [o for o in whole if not in_cup(o, wrist=True)]
        for name in names:
            out[name] = []
            for o in sorted(every[name], key=lambda o: -o["long"] * o["wide"]):
                if 70 < np.hypot(o["x"], o["y"]) < 480 and all(apart(o, p) > 18 for p in out[name]):
                    out[name].append(o)
            out[name].sort(key=lambda o: (not o["fits"], np.hypot(o["x"], o["y"]) if o["fits"] else -o["long"] * o["wide"]))
        return out

    def from_above(name):
        "Those that the desk's camera sees outside the cup. The arm needn't move for that"
        return [o for o in outlines(name) if not in_cup(o)]

    def everywhere(*names):
        out = looks(names, (225, 28), (225, -8), (225, -40), (285, 12))
        return {name: out[name] + [o for o in from_above(name) if all(apart(o, p) > 40 for p in out[name])] for name in names}

    def from_behind(x, y):
        return np.clip(np.hypot(x, y) - 60, 150, 285), np.clip(np.degrees(np.arctan2(y, x)), -60, 90)

    def fetch(o, others):
        if np.hypot(o["x"], o["y"]) > 330 and o["fits"]:  # that far out they often close beside it
            try:
                hook_in(o["x"], o["y"], 285, name)
                o = look_closer(name, *pol(285, np.degrees(np.arctan2(o["y"], o["x"])), 0)[:2])
            except Exception as no:
                print(no)
        held = lift_flat(o, others + [p for p in around if apart(o, p) > 18])
        follow()
        try:
            reach(*c, over, roll=0)
        except Exception:  # something stands on the straight way there: round it, nearer to the base
            reach(*pol(200, np.degrees(np.arctan2(o["y"], o["x"])), over), roll=0)
            reach(*c, over, roll=0)
        for again in range(3):
            if o.get("soft"):
                feel(*c, high - 40, roll=0)  # down until it lies on the others
            else:
                reach(*c, high + 14, roll=0)
            jaws(min(held + 22, 66))
            reach(*c, over, roll=0)
            if o["long"] < 58 and held > 17 or not jaws(0):  # what is longer, or was held by its edge, can lie across the open finger, and come out again
                break
        else:
            raise RuntimeError("it won't come off the fingers")

    around = []  # all that lies flat where it looked last, also what it takes to be in the cup: no finger may come down on that
    lies = everywhere(*names)
    twice = lambda o, name: any(apart(o, p) < 20 for other in names if other != name for p in lies[other])  # it goes by two names
    first, put = {name: sum(o.get("fits", True) and not twice(o, name) for o in lies[name]) for name in names}, dict.fromkeys(names, 0)
    for k, name in enumerate(names * 3):  # the second time only what it has missed or shoved away, and what has come out again with the fingers
        if k and not k % len(names):
            lies = everywhere(*names)
            if not any(lies.values()):
                break
        seen, stuck, bad = lies[name], [], []
        if seen and k % len(names):  # what came before it may have shoved it since
            now = looks([name], from_behind(seen[0]["x"], seen[0]["y"]))[name]
            seen = now + [p for p in seen if all(apart(p, q) > 90 for q in now)] if now else []
        if not seen and (k < len(names) or lies[name]):
            seen = everywhere(name)[name]  # others may have lain on it
            first[name] = max(first[name], len(seen)) if k >= len(names) else len(seen)
            if not seen:
                print(f"I see no {name} outside the cup")
        while seen:
            o, *seen = seen
            stirred = any(apart(o, p) < 80 for p in seen)  # whether it shoves others, or bares the next one
            try:
                fetch(o, seen + stuck)
                seen, stuck, put[name] = seen + stuck, [], put[name] + 1  # those may have room now
            except Exception as no:
                print(no)
                if len(bad) > 9:
                    raise RuntimeError(f"I can't get hold of the last {len(seen + stuck) + 1} {name}")
                stirred = "don't get around" not in str(no)
                if not stirred:
                    stuck.append(o)
                elif any(apart(o, p) < 15 for p in bad) and np.hypot(*(c - (o["x"], o["y"]))) > 140:  # the same again won't help. One that stands looks like a long one that lies further out
                    try:
                        push_over(o["x"], o["y"])
                    except Exception as no:
                        print(no)
                bad.append(o)
            if stirred:
                now = looks([name], from_behind(o["x"], o["y"]))[name]
                seen = [p for p in now if apart(o, p) < 90] + [p for p in seen if apart(o, p) >= 90 and all(apart(p, q) > 18 for q in now)]
            if not seen and stuck:
                far = [p for p in stuck if np.hypot(p["x"], p["y"]) > 300]
                beside = min([(apart(p, b), k, b) for k, p in enumerate(stuck) for b in p.get("beside", ()) if b["long"] < 75], default=None)
                try:
                    if beside:
                        lay_aside(beside[2], stuck)
                    elif far:
                        hook_in(far[0]["x"], far[0]["y"], 290, name)
                    else:
                        raise RuntimeError("they lie too near")
                except Exception as no:
                    raise RuntimeError(f"I can't get at the last {len(stuck)} {name}, at " + ", ".join(f"({p['x']:.0f}, {p['y']:.0f})" for p in stuck) + f": {no}")
                seen, stuck = everywhere(name)[name], []
            if not seen and k < len(names) and put[name] < first[name]:  # the next kind goes on top of all these
                seen = everywhere(name)[name]
    else:
        if any(everywhere(*names).values()):
            raise RuntimeError("some of that still lies outside the cup")
    for name in names:
        if put[name] < first[name]:
            raise RuntimeError(f"I saw {first[name]} {name} at first, but only put {put[name]} in, and see no more: one may lie out of my sight")
    print("none of that lies outside the cup any more")
