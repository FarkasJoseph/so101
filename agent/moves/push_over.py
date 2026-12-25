def push_over(x, y, high=40):
    "Pushes over what stands at (x, y) mm, away from the arm, with the closed jaws: for the first one in a row of dominoes, the nearest to the base. high: how far over the desk it pushes, mm."
    far, way = np.hypot(x, y), np.arctan2(y, x)
    out = np.array([np.cos(way), np.sin(way)])
    jaws(0)
    reach(*(far - 60) * out, 90, 40)
    stroke([(*(far - 60) * out, high), (*(far - 40) * out, high), (*min(far + 12, 392) * out, high)], tilt=40, speed=60)
    reach(*(far - 40) * out, 90, 40)
