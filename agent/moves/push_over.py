def push_over(x, y, high=40, back=False, on=14, beside=24, over=110):
    "Pushes over what stands at (x, y) mm, away from the arm, with the closed jaws: for the first one in a row of dominoes, the nearest to the base. back=True: towards the arm, from behind it, for the farthest one: so nothing slides out of reach. on: how far past it then, mm, for a whole row in case one stops falling. high: how far over the desk it pushes, mm."
    far, way = np.hypot(x, y), np.arctan2(y, x)
    out = np.array([np.cos(way), np.sin(way)])
    jaws(0)
    if not back:
        reach(*(far - 60) * out, 90, 40)
        stroke([(*(far - 60) * out, high), (*(far - 40) * out, high), (*min(far + on - 2, 392) * out, high)], tilt=40, speed=60)
        return reach(*(far - 40) * out, 90, 40)
    for tilt in range(max(20, int((far - 240) / 12.7) * 5), 71, 5):  # as steep as it gets there, or the hand would lean on what stands before it
        try:
            reach(*(far + beside) * out, over, tilt)
            stroke([(*(far + beside) * out, over), (*(far + beside) * out, high), (*(far - on) * out, high), (*(far - on) * out, over)], tilt=tilt, speed=60)
            return
        except Exception as no:
            if tilt == 70 or "out of reach" not in str(no) and "can't" not in str(no):
                raise
