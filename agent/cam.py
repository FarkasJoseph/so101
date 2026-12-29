"""One webcam, in a process of its own. Python lets only one thread of a program run at a time, so with three cameras in the arm's own its maths had to wait for them 90 times a second.

server.py's Webcam starts this: cam.py NUMBER SHELF. The shelf is memory that both of them see, with places for some pictures. Every whole picture goes into the next one of those, and which one that is goes to
stdout as a byte. It ends once nobody reads that any more."""
import sys
from multiprocessing.shared_memory import SharedMemory

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
PLACES = 4


def shelf(memory):
    return np.ndarray((PLACES, HEIGHT, WIDTH, 3), np.uint8, memory.buf)


def torn(im):
    """If USB loses a piece of a JPEG, all below that is shifted sideways, from one row of its 8 x 8 blocks on. Then a seam runs across the whole picture there: 10 and more, and in a whole picture at most 7."""
    row = lambda k: np.ascontiguousarray(im[k:len(im) - 10 + k:8])
    apart = lambda a, b: cv2.reduce(cv2.absdiff(a, b), 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).mean((1, 2)) / im.shape[1]
    last, first = row(7), row(8)
    seam = apart(last, first)
    return seam.max() > 7 and (seam - np.maximum(apart(row(6), last), apart(first, row(9)))).max() > 7


def main(n, name, each=lambda im: None):
    cv2.setNumThreads(1)
    memory, k = SharedMemory(name), 0
    pictures = shelf(memory)
    cap = cv2.VideoCapture(n, cv2.CAP_DSHOW, [  # all at once: set() one after the other, it goes back to raw pictures, and USB is too slow for two cameras of those
        cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"), cv2.CAP_PROP_FRAME_WIDTH, WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT])
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # focusing zooms a little, and eyes.py can't know
    while (got := cap.read())[0] and got[1].shape == (HEIGHT, WIDTH, 3):  # not again once it is lost: its number may be another one's then
        if torn(got[1]):
            continue
        k = (k + 1) % PLACES
        pictures[k] = got[1]
        sys.stdout.buffer.write(bytes([k]))
        sys.stdout.buffer.flush()
        each(got[1])


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
