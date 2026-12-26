def grip_end(name, into=17, z=6):
    "Takes a long thing like the eraser by its end nearer to the base, so that the rest points ahead, as a tool for pull_with(). It has to lie near x 245, y 25, pointing ahead."
    jaws(48)
    reach(205, 15, 125)
    e = outline(name, wrist=True)
    print(name, e)
    t = np.radians(e["turn"]); u = np.array([np.cos(t), np.sin(t)])
    if u[0] < 0: u = -u
    g = np.array([e["x"], e["y"]]) - u * (e["long"]/2 - into)
    roll = np.degrees(np.arctan2(u[1], u[0])) - 90 - np.degrees(np.arctan2(g[1], g[0]))
    if -116 < roll < -109: roll = -109
    if not -109 <= roll <= 39: raise RuntimeError("it lies askew: put it down pointing ahead first")
    reach(*g, 40, roll=roll)
    if feel(*g, z, roll=roll) > 4: raise RuntimeError("a finger came down on something")
    jaws(0)
    reach(*g, 80, roll=roll)
    w = jaws(0)
    if w < 10: raise RuntimeError("it slipped out")
    print("held,", round(w), "mm wide")
