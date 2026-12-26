def lay_cup(deg, r=285, high=72, wide=90):
    "Lays the cup it holds by the far rim on its side on the desk, at deg to the arm's left, its opening toward the base."
    reach(*pol(240, deg, 125), roll=0)
    reach(*pol(280, deg, 125), roll=0)
    for t in (40, 75): reach(*pol(r, deg, 125), tilt=t, roll=0)
    print("laying the cup down stopped", feel(*pol(r, deg, wide - 14), tilt=75, roll=0), "mm early")
    jaws(24)
    reach(*pol(r - 45, deg, wide), tilt=75, roll=0)
    reach(*pol(r - 60, deg, 135), tilt=30, roll=0)
