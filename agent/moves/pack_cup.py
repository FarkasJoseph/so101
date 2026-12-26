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

    def look(name, *views):
        "All of them outside the cup that the wrist's camera sees from there, each once. First the nearest that nothing hides, then of the others the one that shows most: it lies on top"
        every, out = [], []
        for r, w in views:
            reach(*pol(r, w, 130))
            every += [o for o in outlines(name, wrist=True) if o["whole"] and not in_cup(o, r, w)]
        for o in sorted(every, key=lambda o: -o["long"] * o["wide"]):
            if 70 < np.hypot(o["x"], o["y"]) < 480 and all(apart(o, p) > 18 for p in out):
                out.append(o)
        return sorted(out, key=lambda o: (not o["fits"], np.hypot(o["x"], o["y"]) if o["fits"] else -o["long"] * o["wide"]))

    def from_above(name):
        "Those that the desk's camera sees outside the cup. The arm needn't move for that"
        return [o for o in outlines(name) if np.hypot(*(c - (o["x"], o["y"]))) > 90]

    def everywhere(name):
        out = look(name, (225, 28), (225, -8), (225, -40), (285, 12))
        return out + [o for o in from_above(name) if all(apart(o, p) > 25 for p in out)]

    def fetch(o, others):
        held = lift_flat(o, others)
        reach(*c, over, roll=0)
        for again in range(3):
            if o.get("soft"):
                feel(*c, high - 40, roll=0)  # down until it lies on the others
            else:
                reach(*c, high + 14, roll=0)
            jaws(min(held + 22, 66))
            reach(*c, over, roll=0)
            if o["long"] < 58 or not jaws(0):  # what is longer can lie across the open finger, and come out again
                break
        else:
            raise RuntimeError("it won't come off the fingers")

    for k, name in enumerate(names * 2):  # the second time only what has come out again with the fingers
        last = k >= len(names)
        seen, stuck, bad, put = from_above(name) if last else everywhere(name), [], [], 0
        first = sum(o.get("fits", True) for o in seen)
        if not seen and not last:
            print(f"I see no {name} outside the cup")
        while seen:
            o, *seen = seen
            stirred = any(apart(o, p) < 80 for p in seen)  # whether it shoves others, or bares the next one
            try:
                fetch(o, seen + stuck)
                seen, stuck, put = seen + stuck, [], put + 1  # those may have room now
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
                r, w = np.hypot(o["x"], o["y"]), np.degrees(np.arctan2(o["y"], o["x"]))
                now = look(name, (np.clip(r - 60, 150, 285), np.clip(w, -60, 90)))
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
            if not seen:
                seen, stuck = everywhere(name), []
        if put < first:
            raise RuntimeError(f"I saw {first} {name} at first, but only put {put} in, and see no more: one may lie out of my sight")
    print("none of that lies outside the cup any more")
