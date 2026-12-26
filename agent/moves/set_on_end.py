def set_on_end(to, spare=8):
    "Stands the flat domino it holds up on its end at `to` mm, coming in from the arm's right."
    far, v = np.hypot(*to), np.degrees(np.arctan2(to[1], to[0]))
    reach(*pol(200, v - 12, 130))
    reach(*pol(far, v - 12, 110), 90)
    reach(to[0], to[1], 110, 90)
    low = sink(38)
    jaws(25 + spare)
    s = np.array(to) + spare * .375 * np.array([-np.sin(np.radians(v)), np.cos(np.radians(v))])
    reach(s[0], s[1], low + 1, 90)
    snap()
    reach(s[0], s[1], 110, 90)
    reach(*pol(far - 60, v, 120), 60)
