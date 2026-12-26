def drop_in(cup, high=72):
    "Lets go of what it holds over the middle of an open cup at cup=(x, y) mm, jaws in line with the arm so that they fit."
    a = min(np.arctan2(cup[1], cup[0]), np.radians(40)); r = np.hypot(*cup)
    x, y = r*np.cos(a), r*np.sin(a)
    reach(x, y, 135, roll=0)
    reach(x, y, high + 20, roll=0)
    jaws(45)
    reach(x, y, 135, roll=0)
