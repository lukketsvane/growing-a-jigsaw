"""Lay out a procession of figures along the back of the large animal."""

import numpy as np
import shapely as sh
from shapely import affinity

from seams.anchors import breathe

from .gallery import art, outline

# Catalogue numbers, intended centres, maximum dimensions and tilt in degrees.
BODY = [
    (41, 50, 268, 57, 3),
    (38, 125, 262, 60, 2),
    (39, 203, 270, 49, -6),
    (37, 270, 260, 50, -10),
    (34, 327, 236, 64, 5),
    (38, 386, 195, 66, -12),
    (39, 443, 153, 51, 4),
    (20, 411, 107, 48, 20),
    (26, 507, 169, 54, 10),
    (9, 218, 449, 70, 0),
    (31, 393, 380, 43, -17),
    (20, 418, 454, 55, -10),
    (31, 23, 388, 41, -5),
    (26, 84, 301, 37, -1),
    (10, 362, 269, 51, -7),
    (14, 79, 430, 54, 15),
    (41, 365, 45, 34, 41),
    (37, 446, 42, 37, 8),
]
CREW = [
    (31, 116, 362, 47, -2),
    (20, 165, 385, 38, -8),
    (31, 223, 383, 42, 1),
    (26, 275, 359, 38, 7),
    (20, 321, 341, 40, 11),
]


def fit(poly, spec, factor=1.0, space=7.8):
    selected = []
    for i, x, y, width, tilt in spec:
        q = outline(i, width * factor, 0.36)
        q = affinity.rotate(q, tilt, origin="center")
        m = (np.array(q.bounds[:2]) + np.array(q.bounds[2:])) / 2
        q = affinity.translate(q, -m[0], -m[1])
        best = None
        for frac in [1.0, 0.94, 0.88, 0.82]:
            p = breathe(affinity.scale(q, frac, frac, origin=(0, 0)), 4.38)
            grid = np.arange(-18.0, 18.1, 2.25) * factor
            u, v = np.meshgrid(grid, grid)
            pts = np.stack([u.ravel(), v.ravel()], axis=-1)
            pts = pts[np.argsort(np.linalg.norm(pts, axis=1))]
            limit = (best[0] if best else 30.0 * factor) - 0.7 * width * (1 - frac)
            if limit < 0:
                break
            ok = pts[np.linalg.norm(pts, axis=1) <= limit + 0.001]
            contours = sh.polygons(
                sh.get_coordinates(p)[None] + ok[:, None] + [x * factor, y * factor]
            )
            valid = sh.contains(poly, contours)
            if valid.any():
                use = np.flatnonzero(valid)
                valid[use] = ~sh.dwithin(contours[use], poly.boundary, space)
            if valid.any():
                j = np.flatnonzero(valid)[0]
                z = (np.linalg.norm(ok[j]) + 0.7 * width * (1 - frac), contours[j])
                if best is None or z[0] < best[0]:
                    best = z
                if best[0] < 2.0:
                    break
        if best is None:
            continue
        selected.append((best[1], art(i).name))
        poly = poly.difference(best[1])
    return poly, selected
