"""Grow disjoint regions at independent pitches, trace their common boundary once."""

from dataclasses import replace

import cv2
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt

from .anchors import breathe, choose, shape_core
from .board import Board
from .competition import Atlas, bids
from .grow import _render
from .trace import main_components, trace


def mask(poly, size, step):
    m = _render(poly, size, step)[0]
    for ring in poly.interiors:
        m[_render(sh.Polygon(ring), size, step)[0] > 0] = 0
    return m.astype(bool)


def _fill(labels, inside, keep):
    missing = inside & ~keep
    if missing.any():
        if not keep.any():
            raise ValueError("This region needs at least one free piece")
        near = distance_transform_edt(~keep, return_indices=True, return_distances=False)
        labels[missing] = labels[tuple(p[missing] for p in near)]


def _region(layout, model, number, size, step, neck, diameter):
    # Re-evaluate the wall channel on both sides of any inner coastline.
    panel = Atlas(layout)
    if layout.domain.interiors:
        panel.inside = mask(layout.domain, panel.shape, panel.step).astype(np.uint8)
        d = cv2.distanceTransform(np.pad(panel.inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        panel.wall = np.clip(1.0 - d / (0.48 * panel.samples), 0.0, 1.0)
    inside = mask(layout.domain, size, step)
    labels = np.full(size, -1, np.int32)
    best = np.full(size, -np.inf, np.float32)
    locked = np.zeros(size, bool)
    marked = choose(layout, number)
    f = panel.step / step
    for i, raw in enumerate(bids(panel, model, layout)):
        if i in marked:
            poly = breathe(layout.targets[i], diameter)
            a = _render(poly, size, step)[0].astype(bool)
            if np.any(locked & a) or np.any(a & ~inside):
                raise ValueError("A protected drawing crosses another region")
            locked[a] = True
            labels[a] = i
            continue
        row, col = panel.views[i].rect
        l, t = np.maximum(0, np.rint([col.start, row.start] * f).astype(int))
        r, b = np.minimum(size[::-1], np.rint([col.stop, row.stop] * f).astype(int))
        v = np.s_[t:b, l:r]
        # Map by the true cell centres to prevent relative drift between views.
        x = (np.arange(l, r, dtype=np.float32) + 0.5) / f[0] - 0.5 - col.start
        y = (np.arange(t, b, dtype=np.float32) + 0.5) / f[1] - 0.5 - row.start
        score = cv2.remap(raw, *np.meshgrid(x, y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        take = (score > best[v]) & ~locked[v] & inside[v]
        labels[v][take] = i
        best[v][take] = score[take]
    del best
    _fill(labels, inside, labels >= 0)
    free = inside & ~locked
    n = len(layout.targets)
    labels = main_components(labels, n)
    for _ in range(2):
        core = shape_core(labels, n, neck / step.mean()) & free
        _fill(labels, free, core)
    return main_components(labels, n), marked


def compose(
    layouts, model, numbers, resolution=3.45, neck=2.06, diameter=4.75, blur=0.78, fixed=()
):
    """Use one lattice and global piece IDs. Layouts may have holes, the union may not."""
    if len(layouts) != len(numbers):
        raise ValueError("Give each region its own number of landmarks")
    domains = [layout.domain for layout in layouts] + [p for k, p, s in fixed]
    whole = sh.union_all(domains)
    if (
        whole.geom_type != "Polygon"
        or whole.interiors
        or abs(sum(map(sh.area, domains)) - whole.area) > whole.area * 1e-10
    ):
        raise ValueError("Expected disjoint panels filling one simple board")
    extent = np.asarray(whole.bounds[2:])
    if min(whole.bounds[:2]) < -1e-7:
        raise ValueError("Use positive board coordinates")
    size = np.ceil(extent * resolution).astype(int)
    step = extent / size
    size = tuple(size[::-1])
    out = np.full(size, -1, np.int32)
    groups, anchors, targets, openings, names = [], [], [], [], ""
    for k, (layout, number) in enumerate(zip(layouts, numbers)):
        local, ids = _region(layout, model, number, size, step, neck, diameter)
        start = len(targets)
        use = local >= 0
        out[use] = local[use] + start
        groups.extend([k] * len(layout.targets))
        anchors.extend(i + start for i in ids)
        targets.extend(layout.targets)
        openings.extend(replace(o, owner=o.owner + start) for o in layout.openings)
        names += layout.names
    for group, poly, symbol in fixed:
        out[mask(poly, size, step)] = len(targets)
        anchors.append(len(targets))
        targets.append(poly)
        groups.append(group)
        names += symbol
    inside = mask(whole, size, step)
    out[~inside] = -1
    _fill(out, inside, out >= 0)
    faces, domain = trace(out, len(targets), step, sigma=blur / step.mean(), anchors=anchors)
    board = Board(faces, np.asarray(targets, object), openings, names, domain)
    board.audit()
    return board, np.asarray(groups), tuple(anchors)
