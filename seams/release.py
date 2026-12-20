"""Repair necks and a surrounding ring on an unprotected score partition.

These rules use the raster, pixel size and number of labels only. They
never read the requested windows or a performance measure.
"""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects

from .trace import main_components


def supported(labels, count, radius, limit):
    """Keep the original tip within a short distance of its own main core.

    Where erosion separates a lobe, favour a cut across the narrow neck.
    Beyond the reliable portion, extend the closest surviving core.
    """
    if not 0 < radius <= limit:
        raise ValueError("Support radius must be positive and within reach")
    core = np.zeros_like(labels, dtype=bool)
    stay = np.zeros_like(core)
    for i, cut in enumerate(find_objects(labels + 1, max_label=count)):
        if cut is None:
            raise ValueError(f"Lost piece {i + 1}")
        m = np.pad((labels[cut] == i).astype(np.uint8), 1)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        body = dist > min(0.81 * dist.max(), radius)
        n, ids, areas, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=4)
        main = body if n <= 2 else (ids == 1 + areas[1:, cv2.CC_STAT_AREA].argmax())
        core[cut] |= main[1:-1, 1:-1]
        reach = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 5)
        keep = (reach <= limit) & (m > 0)
        if n > 2:
            islands = body & ~main
            other = cv2.distanceTransform((~islands).astype(np.uint8), cv2.DIST_L2, 5)
            keep &= reach <= other
        stay[cut] |= keep[1:-1, 1:-1]
    near = distance_transform_edt(~core, return_distances=False, return_indices=True)
    mask = (labels >= 0) & (~stay)
    out = labels.copy()
    out[mask] = labels[tuple(p[mask] for p in near)]
    return out


def _corridor(patch, i, radius):
    fill = np.pad((patch != i).astype(np.uint8), 1, constant_values=1)
    n, labels = cv2.connectedComponents(fill, connectivity=4)
    if n <= 2:
        return None
    # The border belongs to the exterior. Find a shortest segment to an
    # enclosed island. Index zero is the surrounding piece itself.
    dist, nearest = distance_transform_edt(labels != 1, return_indices=True)
    dist[labels <= 1] = np.inf
    y, x = np.unravel_index(dist.argmin(), dist.shape)
    v, u = nearest[:, y, x]
    take = np.zeros_like(fill)
    cv2.line(take, (x, y), (u, v), 1, max(2, round(2 * radius)), cv2.LINE_8)
    return (take[1:-1, 1:-1] > 0) & (patch == i), patch[y - 1, x - 1]


def open_rings(labels, count, radius):
    """Give enclosed pieces an exit by opening the thinnest part of a ring.

    Run only when the regular contour pass detects multiple rings. A later
    audit must still verify the complete partition.
    """
    out = main_components(labels, count)
    for _ in range(count):
        for i, cut in enumerate(find_objects(out + 1, max_label=count)):
            if cut is None:
                raise ValueError("A piece vanished while opening a ring")
            result = _corridor(out[cut], i, radius)
            if result is None:
                continue
            mask, neighbour = result
            if neighbour < 0 or not mask.any():
                raise ValueError("Cannot open a ring around an exterior void")
            out[cut][mask] = neighbour
            out = main_components(out, count)
            break
        else:
            return out
    raise ValueError("Not all enclosed faces could be released")
