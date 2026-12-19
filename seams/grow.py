"""Allocate the board to competing outlines and trace one copy of each seam."""
import numpy as np
import cv2
import shapely as sh
from scipy.ndimage import distance_transform_edt, find_objects
from .board import Board, coordinates
from .trace import trace, main_components


def _support(labels, count, radius):
    # Reassign only thin tips and fragile islands. Core ownership stays fixed.
    core = np.zeros_like(labels, dtype=bool)
    for i, cut in enumerate(find_objects(labels+1, max_label=count)):
        if cut is None:
            raise ValueError(f"Lost piece {i+1}")
        m = np.pad((labels[cut] == i).astype(np.uint8), 1)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        body = dist > min(.82*float(dist.max()), radius)
        n, g, area, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=4)
        if n > 2:
            body = g == (1+np.argmax(area[1:, cv2.CC_STAT_AREA]))
        core[cut] |= body[1:-1, 1:-1]
    d, near = distance_transform_edt(~core, return_indices=True)
    mask = labels >= 0
    move = mask & (d > radius*.65)
    labels[move] = labels[tuple(p[move] for p in near)]
    return labels


def _render(poly, shape, step, offset=(0, 0)):
    pts = np.rint((coordinates(poly)/step-offset-.5)*8).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [pts], 1, shift=3)
    return m, pts


def allocate(layout, samples=86, penalty=3., neck=1.68, anchors=()):
    count = len(layout.targets)
    pitch = np.sqrt(layout.area/count)
    w, h = layout.domain.bounds[2:]
    size = np.maximum(12, np.rint(np.array([w, h])*samples/pitch)).astype(int)
    step = np.array([w, h])/size
    shape = tuple(size[::-1])
    if layout.domain.equals(sh.box(0, 0, w, h)):
        inside = np.ones(shape, bool)
    else:
        inside = _render(layout.domain, shape, step)[0] > 0
    labels = np.full(shape, -1, np.int32)
    best = np.full(shape, np.inf, np.float32)
    fixed = np.full(shape, -1, np.int32)
    for i, target in enumerate(layout.targets):
        if i in anchors:
            fixed[_render(target, shape, step)[0] > 0] = i
            continue
        a, b = np.array(target.bounds).reshape(2, 2)/step
        lo = np.maximum(0, np.floor(a-samples*1.1).astype(int))
        hi = np.minimum(size, np.ceil(b+samples*1.1).astype(int))
        if (hi <= lo).any():
            raise ValueError("A shape lies outside the board")
        m, points = _render(target, tuple((hi-lo)[::-1]), step, lo)
        hull = np.zeros_like(m)
        cv2.fillConvexPoly(hull, cv2.convexHull(points), 1, shift=3)
        cost = cv2.distanceTransform(1-m, cv2.DIST_L2, 5)
        # Recesses grow more slowly than clear space beyond the convex hull.
        cost *= 1.+penalty*hull
        cost -= cv2.distanceTransform(m, cv2.DIST_L2, 5)
        cost = cv2.GaussianBlur(cost, (0, 0), 1.15)
        cut = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        use = cost < best[cut]
        labels[cut][use] = i
        best[cut][use] = cost[use]
    if (inside & (labels < 0)).any():
        missing = labels < 0
        near = distance_transform_edt(missing, return_indices=True, return_distances=False)
        labels[missing] = labels[tuple(p[missing] for p in near)]
    labels[~inside] = -1
    locked = inside & (fixed >= 0)
    labels[locked] = fixed[locked]
    labels = main_components(labels, count)
    if neck:
        radius = min(neck, .095*pitch)/np.mean(step)
        for _ in range(2):
            labels = _support(labels, count, radius)
            if anchors:
                lost = np.isin(labels, anchors) & ~locked
                if lost.any():
                    near = distance_transform_edt(lost | locked | ~inside, return_indices=True, return_distances=False)
                    labels[lost] = labels[tuple(p[lost] for p in near)]
                labels[locked] = fixed[locked]
    return labels, step


def grow(layout, samples=86, penalty=3., anchors=()):
    n = len(layout.targets)
    last = None
    for amount, neck in [(penalty, 1.68), (.05, 2.15), (0., .3)]:
        try:
            labels, step = allocate(layout, samples, amount, neck, anchors)
            faces, domain = trace(labels, n, step, sigma=samples*.034)
            board = Board(faces, layout.targets, layout.openings, layout.names, domain)
            board.audit()
            return board
        except ValueError as exc:
            last = exc
    raise ValueError(f"Try another seed or simpler shapes. {last}")
