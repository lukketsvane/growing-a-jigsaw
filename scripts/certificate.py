"""Thresholded support under simultaneous bounded score errors.

These routines never use a raster tie-break. At a tie no label owns the
pixel. The CNN scores, independently variable on the fixed lattice, are the
object under test. Contour simplification is a separate measurement.
"""

import numpy as np


def tie_attack(scores, epsilon):
    """Erase all removable strict wins at once on the leading label axis."""
    if epsilon < 0:
        raise ValueError("A perturbation budget must be nonnegative")
    z = np.asarray(scores, dtype=np.float64)
    if z.shape[0] < 2 or not np.isfinite(z).all():
        raise ValueError("Provide at least two finite score fields")
    out = z.reshape(len(z), -1).copy()
    a, b = np.argpartition(out, -2, axis=0)[-2:]
    col = np.arange(len(a))
    lo, hi = out[a, col], out[b, col]
    weak = hi - lo <= 2 * epsilon
    mid = lo[weak] + 0.5 * (hi[weak] - lo[weak])
    out[a[weak], col[weak]] = mid
    out[b[weak], col[weak]] = mid
    return out.reshape(z.shape)


def weighted_threshold(values, mass, quota):
    """Weighted upper order statistic over the last dimension.

    Masses are fractions of the original area. Do not normalize missing mass
    at the boundary. All other dimensions broadcast.
    """
    if not 0.0 < quota <= 1.0:
        raise ValueError("Quota must be in (0, 1]")
    v, w = np.broadcast_arrays(np.asarray(values), np.asarray(mass, dtype=np.float64))
    if w.shape[-1] == 0:
        return np.full(w.shape[:-1], -np.inf)
    if np.any(w < 0) or not np.isfinite(w).all() or np.isnan(v).any():
        raise ValueError("Invalid masses or undefined capacities")
    order = np.argsort(-v, axis=-1, kind="stable")
    c = np.cumsum(np.take_along_axis(w, order, axis=-1), axis=-1)
    # A capacity exactly at the quota is eligible. Saturate roundoff from
    # adding normalized weights at double precision.
    hit = c >= quota - 1.0e-12
    pos = np.take_along_axis(order, hit.argmax(axis=-1, keepdims=True), axis=-1)
    q = np.take_along_axis(v, pos, axis=-1)[..., 0]
    return np.where(hit[..., -1], q, -np.inf)


def measure(fields, ink, owners, indices, weights, p=0.90, q=0.75):
    """Rooted support threshold for the ink, donor and joint obligation.

    Fields and ink have shape [pieces, height, width]. Ink entries are pixel
    area fractions. Mark indices and weights have shape [windows, samples].
    Padded rows, if present, must be removed before calling.
    """
    n = len(fields)
    if n < 2 or np.shape(fields) != np.shape(ink):
        raise ValueError("Mismatched fields")
    if len(owners) != len(weights) or np.any((owners < 0) | (owners >= n)):
        raise ValueError("Invalid list of source labels")
    r = np.asarray(fields).reshape(n, -1)
    a = np.asarray(ink, np.float64).reshape(n, -1)
    totals = a.sum(1, keepdims=True)
    source = weighted_threshold(r, a / np.where(totals > 0, totals, 1.0), p)
    candidate = weighted_threshold(r[:, indices], weights, q)
    candidate[owners, np.arange(len(owners))] = -np.inf
    donor = candidate.max(0)
    joint = np.minimum(source[owners], donor)
    return source, donor, joint


def score_margins(scores):
    """Signed score difference to the leading other drawing."""
    scores = np.asarray(scores)
    if scores.ndim != 3 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("Provide at least two finite [height, width] scores")
    top = np.partition(scores, -2, axis=0)[-2:]
    return scores - np.where(scores == top[1], top[0], top[1])


def clearance(scores, spacing=1.0):
    """Radius to the first non-win, in the units of spacing.

    The finite grid has no adversarial samples outside the frame.
    """
    from scipy.ndimage import distance_transform_edt

    if not np.all(np.isfinite(spacing)) or np.any(np.asarray(spacing) <= 0):
        raise ValueError("Grid spacing must be finite and positive")
    wins = score_margins(scores) > 0
    return np.stack(
        [
            distance_transform_edt(w, sampling=spacing) if not w.all() else np.full(w.shape, np.inf)
            for w in wins
        ]
    )


def support(capacity, source, large=False, steps=32):
    """CPU path propagation with a finite-grid boundary convention."""
    from seams.feedback import rooted

    if capacity.shape != source.shape or steps < 0:
        raise ValueError("Use one same-sized root field for each drawing")
    if capacity.shape[-2] % 2 or capacity.shape[-1] % 2:
        raise ValueError("The training lattice uses even-size grids")
    maps = []
    for a, b in zip(capacity, source):
        d = rooted(a.astype(np.float64), b, large, steps, absolute=True)
        maps.append(d)
    return np.stack(maps)


def grid_fields(scores, source, large=False, steps=32):
    """Independent CPU implementation of the batched lattice operator."""
    return support(score_margins(scores), source, large, steps)


def disk_support(capacity, source, radius, steps=32, tip=2):
    """Reference disk paths on a rectangular lattice, without PyTorch.

    A node u is centred between pixels at 2u and 2u+1 in both axes.
    Each offset induces a partial bijection between nodes and pixels.
    Use the same bijections in reverse to expand the reached nodes.
    """
    from scipy.ndimage import maximum_filter

    c = np.asarray(capacity, dtype=np.float64)
    s = np.asarray(source)
    if c.ndim != 3 or c.shape != s.shape or steps < 0 or tip < 0:
        raise ValueError("Invalid source or propagation depth")
    k, h, w = c.shape
    if h % 2 or w % 2 or not (np.sqrt(0.5) <= radius < np.sqrt(12.5)):
        raise ValueError("The footprint needs an even grid and a supported radius")
    cap = np.full((k, h // 2, w // 2), np.inf)
    views = []

    def axis(t, n):
        a = max(0, (-t + 1) // 2)
        b = min(n // 2, (n - t + 1) // 2)
        return slice(a, b), slice(2 * a + t, 2 * b + t, 2)

    for y in range(-2, 4):
        for x in range(-2, 4):
            if (x - 0.5) ** 2 + (y - 0.5) ** 2 > radius**2:
                continue
            v, j = axis(y, h)
            u, i = axis(x, w)
            node = np.s_[:, v, u]
            pixel = np.s_[:, j, i]
            views.append((node, pixel))
            cap[node] = np.minimum(cap[node], c[pixel])
    score = s.reshape(k, h // 2, 2, w // 2, 2).mean((2, 4))
    root = score.reshape(k, -1).argmax(1)
    route = np.full_like(cap, -np.inf)
    start = (np.arange(k), root // (w // 2), root % (w // 2))
    route[start] = cap[start]
    for _ in range(steps):
        new = np.minimum(cap, maximum_filter(route, size=(1, 3, 3), mode="nearest"))
        if np.array_equal(new, route):
            break
        route = new
    out = np.full_like(c, -np.inf)
    for node, pixel in views:
        out[pixel] = np.maximum(out[pixel], route[node])
    for _ in range(tip):
        out = np.minimum(c, maximum_filter(out, size=(1, 3, 3), mode="nearest"))
    return out
