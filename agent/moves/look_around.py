def look_around():
    "Finds out with the wrist's camera how far the desk is bare in each direction, from 25 cm out to 44 cm, also where the desk's camera can't see: a box, a cable or the edge can be there. Returns {deg to the arm's left, minus for its right: mm}, and prints it. For a place for something larger, all directions that it covers have to be bare."
    ways, outs, bared = range(-30, 43, 3), range(250, 441, 10), {}
    places = {(w, r): (r * np.cos(np.radians(w)), r * np.sin(np.radians(w))) for w in ways for r in outs}
    jaws(40)  # shut, the fingers are in the middle of the picture
    for view in (36, 22, 8, -6, -20, -30):
        try:
            reach(230 * np.cos(np.radians(view)), 230 * np.sin(np.radians(view)), 110)
        except Exception as no:
            print(f"It can't look towards {view} deg: {no}")
            continue
        here = [p for p in places if abs(p[0] - view) < 13]
        for p, ok in zip(here, bare([places[p] for p in here])):
            bared[p] = bared.get(p) or bool(ok)  # what one view hides behind the gripper, the next one shows
    far = {w: next((r for r in outs if not bared.get((w, r))), 450) - 10 for w in ways if any(p[0] == w for p in bared)}
    print("The desk is bare from 25 cm out to so many mm, by deg to the arm's left: " + ", ".join(f"{w}: {r}" if r > 250 else f"{w}: not at all" for w, r in far.items()))
    return far
