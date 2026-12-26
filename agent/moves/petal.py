def petal(deg, r=54, cx=175, cy=52):
    "Where the petal at deg round a flower's middle (cx, cy) mm goes, r mm out."
    a = np.radians(deg)
    return float(cx + r * np.cos(a)), float(cy + r * np.sin(a))
