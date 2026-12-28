def cup_at(cup="clear plastic cup", high=77):
    "Where the middle of an open cup's rim is, (x, y) mm: of the one nearest to the base. Its foot is below that. Raises an error if it doesn't stand."
    for _ in range(4):  # clear plastic is overlooked now and then
        seen = outlines(cup)
        if not seen:
            continue
        s = seen[0]
        top, foot = np.array([s["top_x"], s["top_y"]], float), np.array([s["x"], s["y"]], float)
        for near in (foot, top):
            if at := ring(*near, high=high):
                return np.array(at, float)
        if "clear" not in cup and "glass" not in cup:  # what one can't look through has an outline to go by
            return top if np.hypot(*(top - foot)) < 50 else foot  # the top is sometimes seen far beside the cup
    for t in sorted((t for t in desk.things.values() if t.get("open") and t["name"] == cup), key=lambda t: np.hypot(t["x"], t["y"])):  # in front of something dark the camera over the desk can't tell its rim
        try:
            at = rim(t)[0]
        except Exception:  # the hand can't get over it
            continue
        if at:
            return np.array(at, float)
    raise RuntimeError(f"the {cup} doesn't stand, or something hides it: look at a picture" if seen else f"I see no {cup}")
