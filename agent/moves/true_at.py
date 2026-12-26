def true_at(*corners):
    "Like lies_at(), but with the 1 cm put right that the desk camera is off by near x 130 to 190, as measured on dominoes laid there on 2026-12-26."
    x, y, turn = lies_at(*corners)
    f = float(np.clip((y + 72) / 85, 0, 1))
    return x + 6 * f, y + 3 + 6 * f, turn
