"""The arm's model with a thirteenth of its triangles, for the copies of the desk: 5 MB instead of 62, and each copy loads it four times. So three times as many copies fit into the same memory.
The corners of each part's hull stay where they are, to a tenth of a mm, and by its hull MuJoCo tells what a part touches."""
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

STL = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("more", "<u2")])  # one triangle, after 80 bytes of anything and how many there are
INSIDE, EDGE = 3, 1  # mm: corners of the triangles that are closer together than that become one, and those of the hull


def cells(points, mm):
    return np.unique(np.floor(points * 1000 / mm), axis=0, return_inverse=True)[1].ravel()


def lighter(file):
    corners = np.frombuffer(file.read_bytes()[84:], STL)["corners"].reshape(-1, 3)
    points, which = np.unique(corners, axis=0, return_inverse=True)
    one, hull = cells(points, INSIDE), ConvexHull(points.astype(float)).vertices
    one[hull] = one.max() + 1 + cells(points[hull], EDGE)
    at = np.stack([np.bincount(one, column) for column in points.T], 1) / np.maximum(1, np.bincount(one))[:, None]
    three = one[which.ravel()].reshape(-1, 3)
    three = three[[len({*t}) == 3 for t in three.tolist()]]
    three = three[np.unique(np.sort(three, 1), axis=0, return_index=True)[1]]
    out = np.zeros(len(three), STL)
    out["corners"] = at[three]
    file.write_bytes(bytes(80) + np.uint32(len(three)).tobytes() + out.tobytes())


def light(model):
    """Where that model lies in light. Making it takes 2 s, the first time."""
    there = Path(tempfile.gettempdir()) / f"so101_light_{model.stat().st_mtime:.0f}"
    if not there.exists():
        shutil.copytree(model.parent, ours := Path(tempfile.mkdtemp()) / "model")
        for file in ours.glob("assets/*.stl"):
            lighter(file)
        try:
            ours.replace(there)
        except OSError:  # another copy was faster
            pass
    return there / model.name
