def domino_with_sum(total, goal, name="domino"):
    "Finds the domino whose dots add up to total with the wrist's camera, takes it and lays it on the middle of a flat thing like the sticky note."
    jaws(50)
    reach(230, 0, 130)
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
            img = snap(wrist=True)
            near = [e for e in outlines(name, wrist=True) if e.get("whole", True) and np.hypot(e["x"] - c["x"], e["y"] - c["y"]) < 20]
            if near:
                n = count_dots(near[0], img)
                print(f"from close by I count {n} dots on the one {near[0]['x']} mm ahead, {near[0]['y']} mm to the arm's left")
                if n == total:
                    right.append(near[0])
    if len(right) != 1:
        raise RuntimeError(f"I see {len(right)} dominoes with {total} dots, not one")
    move(name, "on", goal, at=pixel(right[0]["x"], right[0]["y"]))
