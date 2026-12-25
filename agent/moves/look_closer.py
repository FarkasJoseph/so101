def look_closer(name, x, y):
    "How the thing of that name lies that is nearest to (x, y) mm, by the wrist's camera from right behind it: for where the desk's camera can't see, out to 45 cm. A dict like outline()'s."
    far, way = np.hypot(x, y), np.degrees(np.arctan2(y, x))
    for aside in (0, 5, 10, 15):  # the base may not turn quite that far
        try:
            a = np.radians(way - aside * np.sign(way))
            reach(np.clip(far - 28, 130, 285) * np.cos(a), np.clip(far - 28, 130, 285) * np.sin(a), 110)
            break
        except Exception as no:
            why = no
    else:
        raise why
    seen = [o for o in outlines(name, wrist=True) if o["whole"]]
    if not seen:  # a blank back is missed from so near: once more from higher up and further behind
        far = np.clip(far - 65, 130, 250)
        reach(far * np.cos(a), far * np.sin(a), 130)
        seen = [o for o in outlines(name, wrist=True) if o["whole"]]
    if not seen:
        raise RuntimeError(f"the wrist's camera can't see any {name} there")
    return min(seen, key=lambda o: np.hypot(o["x"] - x, o["y"] - y))
