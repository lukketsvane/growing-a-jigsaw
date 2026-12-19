"""Trace each interface once, leaving the points where three faces meet fixed."""
import numpy as np
import cv2
import shapely as sh
from scipy.ndimage import gaussian_filter1d, distance_transform_edt, find_objects
from .board import audit


def main_components(labels, n):
    # For every piece retain its largest 4-connected component. Fill discarded
    # islands from the nearest retained cell, preserving single ownership.
    mask = labels >= 0
    out = labels.copy()
    for _ in range(6):
        bad = np.zeros_like(mask)
        for i, cut in enumerate(find_objects(out+1, max_label=n)):
            if cut is None:
                raise ValueError(f"No seed left for piece {i+1}")
            sel = (out[cut] == i).astype(np.uint8)
            count, ix, sizes, _ = cv2.connectedComponentsWithStats(sel, connectivity=4)
            if count > 2:
                pick = 1+np.argmax(sizes[1:, cv2.CC_STAT_AREA])
                bad[cut] |= (ix != 0) & (ix != pick)
        if bad.any():
            near = distance_transform_edt(bad | ~mask, return_distances=False, return_indices=True)
            out[bad] = out[tuple(p[bad] for p in near)]
        # A diagonal point contact creates a self-touching ring.
        a, b = out[:-1, :-1], out[:-1, 1:]
        c, d = out[1:, :-1], out[1:, 1:]
        corner = ((a == d) & (a != b) & (a != c)) | ((b == c) & (b != a) & (b != d))
        if not corner.any() and not bad.any():
            return out
        for y, x in zip(*np.where(corner)):
            square = out[y:y+2, x:x+2]
            k = square[0, 0] if square[0, 0] == square[1, 1] else square[0, 1]
            if k < 0:
                continue
            for u, v in [(0, 1), (0, 0), (1, 0), (1, 1)]:
                if square[u, v] not in (k, -1):
                    square[u, v] = k
                    break
    return out


def _graph(labels):
    """Integer lattice vertices with directed edges labelled by their left face."""
    h, w = labels.shape
    m = np.pad(labels, 1, constant_values=-1)
    y, x = np.where(m[1:-1, :-1] != m[1:-1, 1:])
    a = (w+1)*y+x
    vert = np.stack([a, a+w+1, m[y+1, x], m[y+1, x+1]], axis=1)
    y, x = np.where(m[:-1, 1:-1] != m[1:, 1:-1])
    a = (w+1)*y+x
    horiz = np.stack([a, a+1, m[y+1, x+1], m[y, x+1]], axis=1)
    neighbours = {}
    owner = {}
    for u, v, left, right in np.concatenate([vert, horiz]).tolist():
        neighbours.setdefault(u, []).append(v)
        neighbours.setdefault(v, []).append(u)
        owner[u, v] = left
        owner[v, u] = right
    return neighbours, owner


def _arcs(labels):
    h, w = labels.shape
    adj, owner = _graph(labels)
    junction = {s for s, edges in adj.items() if len(edges) != 2}
    if (labels >= 0).all():
        junction.update([0, w, h*(w+1), h*(w+1)+w])
    seen = set()
    for start in sorted(junction)+list(adj):
        for nxt in adj[start]:
            if (start, nxt) in seen:
                continue
            left, right = owner[start, nxt], owner[nxt, start]
            vx = [start]
            now = start
            while True:
                seen.add((now, nxt))
                seen.add((nxt, now))
                vx.append(nxt)
                if nxt in junction or nxt == start:
                    break
                a, b = adj[nxt]
                now, nxt = nxt, b if a == now else a
            ids = np.asarray(vx)
            path = np.column_stack((ids % (w+1), ids // (w+1))).astype(float)
            yield left, right, path


def _smooth(points, sigma, tol, increment):
    if len(points) > 2 and sigma > 0.:
        f = min(sigma, len(points)/3.)
        z = gaussian_filter1d(points, f, axis=0, mode="nearest")
        ends = points[[0, -1]] - z[[0, -1]]
        t = np.arange(len(points))
        weights = np.exp(-np.column_stack([t, t[::-1]])/max(f, .2))
        z += weights @ ends
        z[[0, -1]] = points[[0, -1]]
    else:
        z = points
    simple = sh.simplify(sh.LineString(z), tol, preserve_topology=False)
    return sh.get_coordinates(simple)*increment


def _assemble(paths, n):
    # The orientation of each half-edge provides its owner even in thin arms.
    arcs = [dict() for _ in range(n)]
    for i, j, points in paths:
        for key, path in [(i, points), (j, points[::-1])]:
            if key < 0:
                continue
            a = tuple(path[0])
            if a in arcs[key]:
                raise ValueError("Non-simple face at a junction")
            arcs[key][a] = path
    polygons = []
    for arc in arcs:
        if not arc:
            raise ValueError("Missing face")
        first = u = next(iter(arc))
        ring = []
        while u in arc:
            edge = arc.pop(u)
            ring.append(edge[:-1])
            u = tuple(edge[-1])
        if arc or u != first:
            raise ValueError("Face has multiple rings")
        p = sh.Polygon(np.concatenate(ring))
        if not p.exterior.is_ccw:
            raise ValueError("Orientation reversed")
        polygons.append(p)
    return np.array(polygons, dtype=object)


def trace(raster, n, increment, sigma=2.2, anchors=()):
    labels = main_components(raster, n)
    arcs = list(_arcs(labels))
    rectangle = (labels >= 0).all()
    failure = None
    h, w = labels.shape
    for amount in (sigma, .6*sigma, .25*sigma, 0.):
        try:
            paths = [(a, b, _smooth(p, amount*(.5 if a in anchors or b in anchors else 1.),
                                    .115 if amount else 0., increment))
                     for a, b, p in arcs]
            faces = _assemble(paths, n)
            region = (sh.box(0., 0., w*increment[0], h*increment[1])
                      if rectangle else sh.coverage_union_all(faces))
            if region.geom_type != "Polygon" or len(region.interiors):
                raise ValueError("Invalid exterior")
            audit(faces, region)
            return faces, region
        except (ValueError, sh.errors.GEOSException) as exc:
            failure = exc
    raise ValueError(f"Unable to trace this partition. {failure}")
