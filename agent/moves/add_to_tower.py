def add_to_tower(x, y, n, roll=-90):
    "Lays the flat thing it holds on a tower of n flat things at (x, y) mm, long side away from the arm. Returns how high the fingertips were then."
    reach(x, y, 122, roll=roll)
    low = 10 + 10*n
    z = low + feel(x, y, low, roll=roll)
    jaws(36)
    reach(x, y, 122, roll=roll)
    print("number", n + 1, "lies on the tower, let go at", round(z), "mm")
    return z
