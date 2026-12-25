def domino_with_sum(total, goal, name="domino"):
    "Finds the domino whose dots add up to total with the wrist's camera, takes it and lays it on the middle of a flat thing like the sticky note."
    jaws(50)
    reach(230, 0, 130)
    wait(1.5)  # or the picture is blurred
    img = snap(wrist=True)
    seen = [d for d in outlines(name, wrist=True) if d.get("whole", True)]
    dots = [count_dots(d, img) for d in seen]
    for d, n in zip(seen, dots):
        print(f"{n} dots on the one {d['x']} mm ahead, {d['y']} mm to the arm's left")
    right = [d for d, n in zip(seen, dots) if n == total]
    if not right:  # from further off it can miss a dot: count those that are one off again, from right behind them
        for c in [d for d, n in zip(seen, dots) if abs(n - total) == 1][:2]:
            k = 1 - 50 / np.hypot(c["x"], c["y"])
            reach(c["x"] * k, c["y"] * k, 120)
            wait(1.5)
            img = snap(wrist=True)
            near = [e for e in outlines(name, wrist=True) if e.get("whole", True) and np.hypot(e["x"] - c["x"], e["y"] - c["y"]) < 20]
            if near:
                n = count_dots(near[0], img)
                print(f"from close by I count {n} dots on the one {near[0]['x']} mm ahead, {near[0]['y']} mm to the arm's left")
                if n == total:
                    right.append(near[0])
    if len(right) != 1:
        raise RuntimeError(f"I see {len(right)} dominoes with {total} dots, not one")
    d, g = right[0], outline(goal)
    for _ in range(2):  # from right behind it: from further off the place is not exact enough for the fingers
        k = 1 - 50 / np.hypot(d["x"], d["y"])
        reach(d["x"] * k, d["y"] * k, 120)
        wait(1)
        near = [e for e in outlines(name, wrist=True) if e.get("whole", True) and np.hypot(e["x"] - d["x"], e["y"] - d["y"]) < 20]
        if not near:
            raise RuntimeError(f"I lost sight of the {name} with {total} dots")
        d = near[0]
        print(f"from close by it is {d['x']} mm ahead, {d['y']} mm to the arm's left, turned {d['turn']} deg, {d['wide']} mm wide")
    a = np.radians(d["turn"] + 90)
    m, half = np.array([d["x"], d["y"]]), d["wide"] / 2 * np.array([np.cos(a), np.sin(a)])
    pick(pixel(*(m - half), d["high"] / 2), pixel(*(m + half), d["high"] / 2), d["high"])
    place(pixel(g["x"], g["y"]), on=g["high"])
    if not dots_on(total, g, name):
        raise RuntimeError(f"I don't see the {name} with {total} dots on the {goal}")
    print(f"the {name} with {total} dots lies on the {goal}")
