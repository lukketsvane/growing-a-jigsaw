"""An analytic comparator that routes open strokes around occupied material."""
from math import sqrt
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .field import CLIP


def grid(cost, inside):
    """Eight directions with a trapezoidal line integral on valid edges."""
    n = cost.size
    ids = np.arange(n, dtype=np.int32).reshape(cost.shape)
    a, b = [], []
    for du, dv in ((1, 0), (0, 1), (1, 1), (1, -1)):
        x = ids[:(-du or None), max(-dv, 0):(-max(dv, 0) or None)]
        y = ids[du:, max(dv, 0):(min(dv, 0) or None)]
        ok = inside.ravel()[x] & inside.ravel()[y]
        a.append(x[ok])
        b.append(y[ok])
    source, dest = np.concatenate(a), np.concatenate(b)
    value = (cost.ravel()[source]+cost.ravel()[dest])*.5
    diagonal = ((source % cost.shape[1]) != (dest % cost.shape[1])) & (
        (source // cost.shape[1]) != (dest // cost.shape[1]))
    value[diagonal] *= sqrt(2.)
    graph = csr_matrix((value, (source, dest)), shape=(n, n))
    return graph + graph.T


def nearest_other(graph, roots, labels, queries, owners, count):
    """Exact nearest allowed source and path, without one search per piece.

    Each source with a different label differs from the forbidden label in
    at least one bit. Minimize over the union of those opposite bit groups.
    """
    best = np.full(len(queries), np.inf)
    out = [None]*len(queries)
    for bit in range((count-1).bit_length()):
        for value in (0, 1):
            ids = roots[((labels >> bit) & 1) == value]
            where = np.flatnonzero((((owners >> bit) & 1) != value))
            if not len(ids) or not len(where):
                continue
            d, prev, start = dijkstra(graph, indices=ids, min_only=True, return_predecessors=True)
            take = where[d[queries[where]] < best[where]]
            for i in take:
                k = queries[i]
                best[i] = d[k]
                end = start[k]
                path = [k]
                while k != end:
                    k = prev[k]
                    if k < 0:
                        raise ValueError("Broken path to source")
                    path.append(k)
                out[i] = np.asarray(path)
    return out, best


def paths(layout, panel, avoid=4., rim=1., launch=.055, thin=2):
    if not layout.openings or len(layout.targets) == 1:
        return
    h, w = panel.shape
    ys = np.arange(thin//2, h, thin)
    xs = np.arange(thin//2, w, thin)
    ix = np.ix_(ys, xs)
    d = panel.best[ix]*CLIP
    ids = panel.who[ix]
    inside = panel.inside[ix] > 0
    target = np.clip(1. + d/.086, 0., 2.5)
    cost = 1.+avoid*target+rim*np.maximum(0., 4.*panel.wall[ix]-3.)
    graph = grid(cost, inside)
    maximum = np.zeros(len(layout.targets), dtype=np.float32)
    np.maximum.at(maximum, ids[inside], d[inside])
    core = (ids >= 0) & (d >= np.minimum(.077, .74*maximum)[ids]) & inside & (d > 0.)
    roots = np.flatnonzero(core)
    ends = np.array([o.path[-1] for o in layout.openings])
    dirs = ends-np.array([o.path[0] for o in layout.openings])
    ask = (ends+launch*panel.pitch*dirs/np.linalg.norm(dirs, axis=1)[:, None])/panel.step
    slots = np.rint((ask-.5-thin//2)/thin).astype(np.int32)
    slots = np.clip(slots, 0, np.array(core.shape[::-1])-1)
    query = slots[:, 1]*core.shape[1]+slots[:, 0]
    owners = np.asarray([o.owner for o in layout.openings])
    routes, lengths = nearest_other(graph, roots, ids[core], query, owners, len(layout.targets))
    for opening, path, length in zip(layout.openings, routes, lengths):
        if path is None:
            continue
        donor = ids.flat[path[-1]]
        points = np.column_stack((xs[path % len(xs)], ys[path // len(xs)]))
        route = np.vstack([opening.path, (points+.5)*panel.step])
        yield donor, opening, route, length*thin/panel.samples


def corridors(layout, panel, size=1., avoid=4., limit=6., launch=.055, force=0.):
    """Thicken a short path to each mouth, then score as a signed-distance union."""
    offers = [v.distance*CLIP for v in panel.views]
    for j, opening, route, cost in paths(layout, panel, avoid=avoid, launch=launch):
        if cost > limit:
            continue
        a, b = panel.views[j].rect
        pts = np.rint((route/panel.step-[b.start+.5, a.start+.5])*8.).astype(np.int32)
        free = np.ones(offers[j].shape, np.uint8)
        cv2.polylines(free, [pts], False, 0, 1, shift=3)
        gap = cv2.distanceTransform(free, cv2.DIST_L2, 5)/panel.samples
        radius = size*max(2.04, opening.radius)/panel.pitch
        value = radius-gap
        if force:
            old = np.maximum(0., CLIP*panel.best[a, b])
            value += old*np.clip(2.-gap/radius, 0., 1.)*force
        offers[j] = np.maximum(offers[j], value)
    return offers
