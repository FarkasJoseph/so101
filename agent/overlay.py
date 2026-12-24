"""Finds the keyboard in the picture of the webcam above it, so that the live page can draw the keys on it. By colour: the keys around the
letters are teal on this one. That is only for whoever watches. The arm doesn't know of it.
"""
import cv2
import numpy as np

TEAL = (82, 70, 90), (100, 255, 255)  # hue, saturation and brightness, as OpenCV has them
# The teal keys, in typist.py's units: the middle across and down, and how wide
CAPS = [(13.5, 0, 2), (.25, 1, 1.5), (15.25, 1, 1), (.375, 2, 1.75), (13.375, 2, 2.25), (15.25, 2, 1), (.625, 3, 2.25), (12.625, 3, 1.75), (14.25, 3.25, 1),
        (.125, 4, 1.25), (1.375, 4, 1.25), (2.625, 4, 1.25), (10.125, 4, 1.25), (11.375, 4, 1.25), (13.25, 4.25, 1), (14.25, 4.25, 1), (15.25, 4.25, 1)]
K, EDGE = 20, 1.5  # pixels for a key in the drawing of those that the picture is held against, and keys around it
SMALL = 4  # the first, rough search is in a picture this much smaller
SURE = .9  # how alike the two have to be: a right one gets .95 or more, a wrong one about .7
STEPS = (61, False), (31, False), (31, True), (15, True), (5, True)  # how much to blur both, and whether to allow for perspective yet


def drawing():
    im = np.zeros((round((5 + 2 * EDGE) * K), round((15.5 + 2 * EDGE) * K)), np.uint8)
    for x, y, wide in CAPS:
        a, b = ([(x + EDGE + side * (wide / 2 - .06)) * K, (y + EDGE + side * .44) * K] for side in (-1, 1))
        cv2.rectangle(im, *(tuple(int(v) for v in np.round(p)) for p in (a, b)), 255, -1)
    return im


DRAWN = drawing()


def roughly(teal):
    """Tries it turned and sized every way. Returns the matrix from the picture to the drawing, for the best."""
    h, w = teal.shape
    small = cv2.blur(cv2.copyMakeBorder(cv2.resize(teal, (w // SMALL, h // SMALL), interpolation=cv2.INTER_AREA), 60, 60, 60, 60, cv2.BORDER_CONSTANT), (3, 3))
    best = (0, None)
    for turn in np.radians(range(0, 360, 8)):
        for pitch in (8, 9.5, 11, 13):  # pixels a key, in the small picture
            for squash in (.8, 1):  # looking at it from the side
                M = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.diag([1, squash]) * pitch / K
                corners = M @ [[0, DRAWN.shape[1], 0, DRAWN.shape[1]], [0, 0, DRAWN.shape[0], DRAWN.shape[0]]]
                low, size = corners.min(1), np.ptp(corners, 1).astype(int) + 1
                if size[0] >= small.shape[1] or size[1] >= small.shape[0]:
                    continue
                turned = cv2.warpAffine(DRAWN, np.c_[M, -low], size.tolist(), flags=cv2.INTER_AREA)
                _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(small, turned, cv2.TM_CCOEFF_NORMED))
                if score > best[0]:
                    best = score, np.linalg.inv(np.vstack([np.c_[M, at - low - 60], [0, 0, 1]])) @ np.diag([1 / SMALL, 1 / SMALL, 1])
    return best[1]


def find(picture, guess=None):
    """The matrix that takes a place on the keyboard, (across, down, 1) in keys, to a pixel. Or None. guess: what it was before."""
    teal = cv2.morphologyEx(cv2.inRange(cv2.cvtColor(picture, cv2.COLOR_BGR2HSV), *TEAL), cv2.MORPH_OPEN, np.ones((3, 3)))
    onto = np.array([[K, 0, EDGE * K], [0, K, EDGE * K], [0, 0, 1.]])  # from keys to the drawing
    H = roughly(teal) if guess is None else onto @ np.linalg.inv(guess)
    if H is None:
        return None
    half, H = cv2.resize(teal, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), H @ np.diag([2, 2, 1])
    try:
        for blur, far in STEPS if guess is None else STEPS[2:]:
            H = (H / H[2, 2])[:3 if far else 2].astype(np.float32)
            sure, H = cv2.findTransformECC(half, DRAWN, H, cv2.MOTION_HOMOGRAPHY if far else cv2.MOTION_AFFINE, (3, 80, 1e-4), None, blur)
            H = np.vstack([H, [0, 0, 1]])[:3]
    except cv2.error:  # they have nothing in common
        return None
    H = np.diag([2, 2, 1]) @ np.linalg.inv(H) @ onto
    return (H / H[2, 2]).tolist() if sure > SURE else None
