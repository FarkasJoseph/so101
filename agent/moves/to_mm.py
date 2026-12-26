def to_mm(x, y, z, close, mm_open, up=110):
    "Goes down at (x, y) mm to fingertip height z with the jaws closing along close deg, opens to mm_open and goes up."
    import numpy as np
    r = (close - np.degrees(np.arctan2(y, x)) + 125) % 180 - 125
    if r < -109: r = -109
    reach(x, y, up, roll=float(r))
    left = feel(x, y, z, roll=float(r))
    if left > 4: print(f"stopped {left:.0f} mm early")
    jaws(mm_open)
    reach(x, y, up, roll=float(r))
