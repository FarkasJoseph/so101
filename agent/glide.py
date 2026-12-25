"""When the arm is where on its way past a row of poses: as fast as its joints may, and without a stop at each pose. Nothing in here moves it, Hands.go() does.
"""
import numpy as np

from skills import HZ


def glide(rows, fastest, pull, last=0):
    """How much of each of the rows (deg) is in the goal at each tick on the way through them, and at which ticks it rounds each. No joint goes faster than `fastest` (deg/s) or is
    pulled harder than `pull` (deg/s2), and the last stretch takes `last` seconds or more. Every goal is the mean of where steady speeds would have the arm in a short while around
    that tick: that way it starts and stops gently, and cuts each corner by a cm or so."""
    far = np.abs(np.diff(rows, axis=0)).max(1)
    seconds = np.maximum(np.maximum(far / fastest, np.sqrt(far / pull)), 1 / HZ)
    seconds[1:-1] = np.maximum(seconds[1:-1], fastest / pull)  # or it would cut both corners of a short stretch at once
    seconds[-1] = max(seconds[-1], last)
    speeds = np.vstack([0 * rows[0], np.diff(rows, axis=0) / seconds[:, None], 0 * rows[0]])
    t, n = np.r_[0, np.cumsum(seconds)], max(1, int(np.abs(np.diff(speeds, axis=0)).max() * HZ / pull))
    while True:
        ticks = np.arange(-n, np.ceil(t[-1] * HZ) + n + 1) / HZ
        shares = np.array([np.convolve(np.interp(ticks, t, one), np.ones(n) / n, "valid") for one in np.eye(len(rows))]).T
        if np.abs(np.diff(shares @ rows, 2, axis=0)).max() * HZ ** 2 <= pull:
            return shares[2:-1], t * HZ + n / 2  # without the ticks at which it stands
        n += 1
