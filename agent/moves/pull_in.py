def pull_in(x, y, turn, by=50, side=0):
    "Pulls a flat domino nearer to the base with the closed fingertips behind its far end. side: mm more to the arm's left."
    u = np.radians(turn)
    a = np.array([x, y]) + 40*np.array([np.cos(u), np.sin(u)]) + (0, side)
    b = a - by*np.array([np.cos(u), np.sin(u)])
    jaws(0)
    reach(*a, 60)
    stroke([(*a, 60), (*a, 4), (*b, 4), (*(b + 6*np.array([np.cos(u), np.sin(u)])), 4), (*b, 60)])
    jaws(40)
