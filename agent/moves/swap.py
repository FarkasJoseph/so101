def swap(a, b):
    "Two things change places."
    to_a, to_b = find(a)[0], find(b)[0]
    job((a, "at", to_b), (b, "at", to_a))
