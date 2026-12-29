"""Finds out from the desk's own grain how far off the camera over the desk is, and puts that right. The wrist's camera hangs on the arm, so it knows where what it
sees is. Where both see the same bit of wood, the other one has to say the same place. Nothing has to move for that, and no agent has to look."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from eyes import Eye, level

MOST = 6000  # bits of wood that it goes by, the clearest ones: with 20000 a look took 14 s
FINE = 2.5  # pixels for a mm, on a map of the desk
PART = 60, -330, 330, 660  # of the desk, mm: where that map begins, ahead and across, and how large it is
NEAR, SAME = 70, 1.6  # mm: how far off it can be at most, and how much the pieces of one picture may differ in that. The arm turned by 4 deg is 25 mm off far out
FINGERS = np.int32([(0, 0), (330, 0), (560, 250), (560, 340), (420, 560), (330, 720), (0, 720)])  # they cover that part of the wrist's picture


def matches(theirs, looks, much):
    """Which of these descriptions belong together: [(number of the one, of the other)]. It looks among the most similar ones only: going through all 20,000 by 20,000 took 14 s."""
    found = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48)).knnMatch(theirs, looks, k=2)
    return [(p[0].queryIdx, p[0].trainIdx) for p in found if len(p) == 2 and p[0].distance < much * p[1].distance]


def flat(im, eye):
    """What is special about the grain, on the map: (places in mm, SIFT's descriptions)."""
    (x0, y0, dx, dy), n = PART, FINE
    x, y = [v.ravel() for v in np.meshgrid(x0 + np.arange(dx * n) / n, y0 + np.arange(dy * n) / n, indexing="ij")]
    p = np.c_[x, y, level(eye.desk, x, y)]
    where = np.float32(np.where(((p - eye.at) @ eye.R[:, 2])[:, None] > 20, eye.pixel(p), -1)).reshape(int(dx * n), int(dy * n), 2)
    light, _, yellow = cv2.split(cv2.cvtColor(cv2.GaussianBlur(im, (9, 9), 0), cv2.COLOR_BGR2LAB))
    wood = cv2.erode(np.uint8((yellow > 128) & (light > 25) & (light < 215)), np.ones((15, 15), np.uint8))  # not what lies on it, nor its edges
    grey = cv2.createCLAHE(4, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    spots, looks = cv2.SIFT_create(MOST, contrastThreshold=.008).detectAndCompute(cv2.remap(grey, where, None, cv2.INTER_LINEAR), cv2.remap(wood, where, None, cv2.INTER_NEAREST))
    return np.array([(x0 + s.pt[1] / n, y0 + s.pt[0] / n) for s in spots]).reshape(-1, 2), looks


def compare(eye, desk, views):
    """[(where bits of wood are, where the camera over the desk sees them)], for each of the wrist's views, [(picture, Eye)], that shows enough of them. desk: flat() of that camera's picture."""
    (seen, looks), found = desk, []
    for view, at in views:
        true, theirs = flat(cv2.fillPoly(view.copy(), [FINGERS], (0, 0, 0)), at)
        if len(true) < 30 or len(seen) < 30:
            continue
        pairs = matches(theirs, looks, .85)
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
    found = compare(eye, flat(im, eye), views)
    if len(found) < 6:
        return None
    halves = found[::2], found[1::2]
    return better(eye, found), error(eye, eye, found), max(error(eye, better(eye, a), b) for a, b in (halves, halves[::-1]))


def moved(eye, before, now):
    """(the Eye as it is since somebody has moved it, how far off the old one is (mm)), by two pictures of the bare desk from there: black where they don't show that. None: it can't be told."""
    (true, looks), (seen, theirs) = flat(before, eye), flat(now, eye)
    if min(len(true), len(seen)) < 100:
        return None
    pairs = matches(looks, theirs, .8)
    a, b = true[[i for i, _ in pairs]], seen[[j for _, j in pairs]]
    fits = cv2.findHomography(np.float32(a), np.float32(b), cv2.RANSAC, 2)[1] if len(pairs) > 20 else None
    if fits is None or fits.sum() < 60:
        return None
    found = [(a[fits.ravel() > 0], b[fits.ravel() > 0])]
    new = better(eye, found)
    return (new, error(eye, eye, found)) if error(eye, new, found) < 1.5 else None


def back(turn, places):
    """Where places on the desk are for the arm, once it has been turned (deg, to its left) and shifted (mm) on it like that. They are as it had them before."""
    return (Rotation.from_euler("z", -turn[0], degrees=True).apply(np.c_[np.subtract(places, turn[1:]), np.zeros(len(places))]))[:, :2]


def forth(turn, places):
    """back() the other way round."""
    return Rotation.from_euler("z", turn[0], degrees=True).apply(np.c_[places, np.zeros(len(places))])[:, :2] + turn[1:]


def turned(found):
    """By compare()'s pairs: how the arm has been turned and shifted since that camera was measured, for back(), and how far off that wood is without that and with it (mm)."""
    true, seen = [np.concatenate(v) for v in zip(*found)]
    turn = least_squares(lambda turn: ((back(turn, seen) - true) / 2).ravel(), np.zeros(3), loss="soft_l1").x
    return turn, *[float(np.median(np.linalg.norm(p - true, axis=1))) for p in (seen, back(turn, seen))]


def after(eye, turn):
    """A camera beside the arm, which stayed where it was as the arm was turned like that."""
    way = Rotation.from_euler("z", -turn[0], degrees=True)
    return Eye([*(way * Rotation.from_rotvec(eye.camera[:3])).as_rotvec(), *back(turn, [eye.at[:2]])[0], eye.at[2], eye.camera[6]], eye.desk, eye.size, eye.bent)
