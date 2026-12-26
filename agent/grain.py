"""Finds out from the desk's own grain how far off the camera over the desk is, and puts that right. The wrist's camera hangs on the arm, so it knows where what it
sees is. Where both see the same bit of wood, the other one has to say the same place. Nothing has to move for that, and no agent has to look."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from eyes import Eye, level

FINE = 2.5  # pixels for a mm, on a map of the desk
PART = 60, -330, 330, 660  # of the desk, mm: where that map begins, ahead and across, and how large it is
NEAR, SAME = 18, 1.6  # mm: how far off it can be at most, and how much the pieces of one picture may differ in that
FINGERS = np.int32([(0, 0), (330, 0), (560, 250), (560, 340), (420, 560), (330, 720), (0, 720)])  # they cover that part of the wrist's picture


def flat(im, eye):
    """What is special about the grain, on the map: (places in mm, SIFT's descriptions)."""
    (x0, y0, dx, dy), n = PART, FINE
    x, y = [v.ravel() for v in np.meshgrid(x0 + np.arange(dx * n) / n, y0 + np.arange(dy * n) / n, indexing="ij")]
    p = np.c_[x, y, level(eye.desk, x, y)]
    where = np.float32(np.where(((p - eye.at) @ eye.R[:, 2])[:, None] > 20, eye.pixel(p), -1)).reshape(int(dx * n), int(dy * n), 2)
    light, _, yellow = cv2.split(cv2.cvtColor(cv2.GaussianBlur(im, (9, 9), 0), cv2.COLOR_BGR2LAB))
    wood = cv2.erode(np.uint8((yellow > 128) & (light > 25) & (light < 215)), np.ones((15, 15), np.uint8))  # not what lies on it, nor its edges
    grey = cv2.createCLAHE(4, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    spots, looks = cv2.SIFT_create(20000, contrastThreshold=.008).detectAndCompute(cv2.remap(grey, where, None, cv2.INTER_LINEAR), cv2.remap(wood, where, None, cv2.INTER_NEAREST))
    return np.array([(x0 + s.pt[1] / n, y0 + s.pt[0] / n) for s in spots]).reshape(-1, 2), looks


def compare(eye, im, views):
    """[(where bits of wood are, where the camera over the desk sees them)], for each of the wrist's views, [(picture, Eye)], that shows enough of them."""
    (seen, looks), found = flat(im, eye), []
    for view, at in views:
        true, theirs = flat(cv2.fillPoly(view.copy(), [FINGERS], (0, 0, 0)), at)
        if len(true) < 30 or len(seen) < 30:
            continue
        pairs = [(a.queryIdx, a.trainIdx) for a, b in cv2.BFMatcher().knnMatch(theirs, looks, k=2) if a.distance < .85 * b.distance]
        a, b = true[[i for i, _ in pairs]], seen[[j for _, j in pairs]]
        near = np.linalg.norm(a - b, axis=1) < NEAR
        if near.sum() < 8:
            continue
        a, b = a[near], b[near]
        _, fits = cv2.estimateAffinePartial2D(np.float32(a), np.float32(b), method=cv2.RANSAC, ransacReprojThreshold=SAME)
        if (fits := fits.ravel() > 0).sum() > 15:
            found.append((a[fits], b[fits]))
    return found


def better(eye, found):
    """The Eye that sees them where they are."""
    true, seen = [np.concatenate(v) for v in zip(*found)]
    weight = np.concatenate([np.full((len(a), 1), len(a) ** -.5) for a, _ in found])
    places, pixels = [np.c_[p, level(eye.desk, *p.T)] for p in (true, seen)]
    pixels = eye.pixel(pixels)

    def off(camera):
        return np.r_[((Eye(camera, eye.desk, eye.size).pixel(places) - pixels) * weight).ravel(), (camera[6] - eye.camera[6]) * 20]  # it is still the same lens
    return Eye(least_squares(off, eye.camera, loss="soft_l1", f_scale=.5, x_scale=[.01] * 3 + [3] * 3 + [.01]).x, eye.desk, eye.size)


def error(eye, now, found):
    """How far off `now` is, mm: found was seen by `eye`."""
    return float(np.median([np.linalg.norm(now.place(eye.pixel([*b, level(eye.desk, *b)])) - a) for true, seen in found for a, b in zip(true[::3], seen[::3])]))


def refit(eye, im, views):
    """(a better Eye, how far off the old one is, how far off the better one is at views that it wasn't made from), or None if they don't show enough."""
    found = compare(eye, im, views)
    if len(found) < 6:
        return None
    halves = found[::2], found[1::2]
    return better(eye, found), error(eye, eye, found), max(error(eye, better(eye, a), b) for a, b in (halves, halves[::-1]))
