def pour_out(deg, z=140):
    "Tips the cup it holds by the far rim toward the base, over the desk at deg to the arm's left, shakes it and holds it upright again."
    reach(*pol(240, deg, 115), roll=0)
    reach(*pol(280, deg, 125), roll=0)
    for t in (45, 75, 90, 105): reach(*pol(285, deg, z), tilt=t, roll=0)
    stroke([pol(r, deg, z) for r in (295, 280, 295, 280, 295, 300)], tilt=105, roll=0, speed=150)
    stroke([pol(r, deg, z) for r in (300, 315, 300, 315, 300)], tilt=115, roll=0, speed=150)  # what still sticks in it
    for t in (75, 45, 0): reach(*pol(280, deg, z - 15), tilt=t, roll=0)
