def lay(x, y):
    "Lays a flat thing it holds down at (x, y) mm, its long side pointing away from the arm."
    up = 105 if np.hypot(x, y) < 190 else 120
    reach(x, y, up, roll=-90)
    feel(x, y, 7, roll=-90)
    jaws(35)
    reach(x, y, up, roll=-90)
