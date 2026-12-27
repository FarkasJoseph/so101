def pack_cup(*names, cup="clear plastic cup", at=None, high=72):
    "Puts everything of these names that lies on the desk into an open cup, in that order, so the last one ends up on top. In a heap it takes what lies on top first, looks at that place again after each, and holds soft ones gently. at: the middle of the cup, mm, if it is known."
    c = np.array(at if at is not None else cup_at(cup, high), float)
    apart = lambda o, p: np.hypot(o["x"] - p["x"], o["y"] - p["y"])
    for over in (135, 120, 105):  # mm: far out it doesn't get as high
        try:
            reach(*c, over, roll=0)
            break
        except Exception:
            if over == 105:
                raise

    def in_cup(o, r, w):
        "What is in there lies up to 7 cm over the desk, so it seems to be further from the camera, which is 10 cm behind the fingertips"
        ahead = c - pol(r - 100, w, 0)[:2]
        (ax, ay), (x, y) = ahead / np.linalg.norm(ahead), (o["x"], o["y"]) - c
        return -55 < x * ax + y * ay < 150 and abs(x * ay - y * ax) < 55

    def follow():
        "The cup slides when a finger or a domino knocks against it"
        nonlocal c
        now = ring(*c, high=high)
        if now and np.hypot(*(c - now)) > 5:
            print(f"the cup has moved by {np.hypot(*(c - now)):.0f} mm")
            c = np.array(now)

    def inside(o):
        "Is that in the cup, for the desk's camera? What lies up to 5 cm over the desk seems to be further from it"
        away = c - mm(pixel(*c), 50)
        far, (x, y) = np.hypot(*away), (o["x"], o["y"]) - c
        return -30 < (x * away[0] + y * away[1]) / far < far + 30 and abs(x * away[1] - y * away[0]) / far < 34

    def looks(names, *views):
        "All of these names outside the cup that the wrist's camera sees from there, each once. First the nearest that nothing hides, then of the others the one that shows most: it lies on top"
        every, out = {name: [] for name in names}, {}
        for r, w in views:
            reach(*pol(r, w, 130))
            follow()
            for name in names:
                every[name] += [o for o in outlines(name, wrist=True) if o["whole"] and not in_cup(o, r, w)]
        for name in names:
            out[name] = []
            for o in sorted(every[name], key=lambda o: -o["long"] * o["wide"]):
                if 70 < np.hypot(o["x"], o["y"]) < 480 and all(apart(o, p) > 18 for p in out[name]):
                    out[name].append(o)
            out[name].sort(key=lambda o: (not o["fits"], np.hypot(o["x"], o["y"]) if o["fits"] else -o["long"] * o["wide"]))
        return out

    def from_above(name):
        "Those that the desk's camera sees outside the cup. The arm needn't move for that"
        return [o for o in outlines(name) if not inside(o)]

    def everywhere(*names):
        out = looks(names, (225, 28), (225, -8), (225, -40), (285, 12))
        return {name: out[name] + [o for o in from_above(name) if all(apart(o, p) > 40 for p in out[name])] for name in names}

    def from_behind(x, y):
        return np.clip(np.hypot(x, y) - 60, 150, 285), np.clip(np.degrees(np.arctan2(y, x)), -60, 90)

    def left():
        "What still lies outside: one look from above for all of them, and one by the wrist's camera wherever something lay too far out for that"
        spots = []
        for x, y in far_out:
            if all(np.hypot(x - a, y - b) > 80 for a, b in spots):
                spots.append((x, y))
        out = looks(names, *[from_behind(*p) for p in spots])
        return {name: out[name] + [o for o in from_above(name) if all(apart(o, p) > 40 for p in out[name])] for name in names}

    def fetch(o, others):
        if np.hypot(o["x"], o["y"]) > 330 and o["fits"]:  # that far out they often close beside it
            try:
                hook_in(o["x"], o["y"], 285, name)
                o = look_closer(name, *pol(285, np.degrees(np.arctan2(o["y"], o["x"])), 0)[:2])
            except Exception as no:
                print(no)
        held = lift_flat(o, others)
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

    lies, far_out = everywhere(*names), []
    first, put = {name: sum(o.get("fits", True) for o in lies[name]) for name in names}, dict.fromkeys(names, 0)
    for k, name in enumerate(names * 3):  # the second time only what it has missed or shoved away, and what has come out again with the fingers
        if k and not k % len(names):
            lies = left()
            if missing := [n for n in names if not lies[n] and put[n] < first[n]]:
                lies |= everywhere(*missing)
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
            if np.hypot(o["x"], o["y"]) > 240:
                far_out.append((o["x"], o["y"]))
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
        if any(left().values()):
            raise RuntimeError("some of that still lies outside the cup")
    for name in names:
        if put[name] < first[name]:
            raise RuntimeError(f"I saw {first[name]} {name} at first, but only put {put[name]} in, and see no more: one may lie out of my sight")
    print("none of that lies outside the cup any more")
