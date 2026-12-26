def pull_with(r, roll, a=41.5, to=15, z=7, r2=None):
    "Presses the end of what grip_end() holds on a flat thing beyond 42 deg to the arm's left and pulls it in: r mm from the base at the start, r2 at the end, roll 28 to 39 points the tool to the left, a and to in deg. Moves it 1 to 5 cm: look and repeat."
    r2 = r2 or r
    reach(*pol(r, 20, 80), roll=roll)
    reach(*pol(r, a, 45), roll=roll)
    h = z + feel(*pol(r, a, z), roll=roll)
    print("fingertips at", round(h))
    ds = np.linspace(a, to, 6)
    stroke([pol(r + (r2 - r) * i / 5, d, h - 2) for i, d in enumerate(ds)], roll=roll, speed=35)
    reach(*pol(r2, to, 80), roll=roll)
