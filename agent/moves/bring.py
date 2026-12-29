def bring(x, y, r, a):
    "Takes the flat domino near (x, y) mm and lays it r mm out, a deg to the arm's left, pointing away from the base."
    if np.hypot(x, y) > 325:
        hook_in(x, y, 300); x, y = 300*np.array([x, y])/np.hypot(x, y)
    w = lift_flat(look_closer("domino", x, y))
    reach(*pol(r, a, 100)); feel(*pol(r, a, 8)); jaws(w + 14); reach(*pol(r, a, 100))
