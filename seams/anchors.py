"""Keep reference drawings legible while the surrounding pieces grow.

This optional illustration pass is separate from the unpinned experiment.
Its output is a single shared partition. Highlighted shapes are actual faces.
"""

import cv2
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter1d
from scipy.spatial import cKDTree

from .board import Board
from .competition import Atlas, bids, contest, project
from .grow import _render
from .metrics import width_mask
from .trace import trace


def even_points(poly, spacing=0.6):
    v = np.array(poly.exterior.coords)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    n = max(40, round(s[-1] / spacing))
    t = np.arange(n) * s[-1] / n
    return np.column_stack([np.interp(t, s, p) for p in v.T]), s[-1] / n


def breathe(poly, diameter=4.4, iterations=10):
    """Repel opposing walls of a curved limb and the slit beside it."""
    u, ds = even_points(poly, diameter / 6.0)
    n = len(u)
    original = gaussian_filter1d(u, 0.9, axis=0, mode="wrap")
    u = original.copy()
    for _ in range(iterations):
        i, j = cKDTree(u).query_pairs(diameter, output_type="ndarray").T
        delta = np.minimum(j - i, n - (j - i)) * ds
        far = delta > 1.47 * diameter
        if not far.any():
            break
        i, j = i[far], j[far]
        vec = u[i] - u[j]
        d = np.linalg.norm(vec, axis=1)
        w = np.maximum(0.0001, (diameter - d) / diameter)
        push = (w * w * diameter / np.maximum(d, 0.00001))[:, None] * vec
        mass = np.bincount(i, w, n) + np.bincount(j, w, n)
        force = np.column_stack([np.bincount(i, q, n) - np.bincount(j, q, n) for q in push.T])
        diff = force / (mass + 0.05)[:, None]
        u += 0.68 * gaussian_filter1d(diff, 1.08, axis=0, mode="wrap") - 0.035 * (u - original)
        u = gaussian_filter1d(u, 0.51, axis=0, mode="wrap")
    target = sh.Polygon(u)
    if not target.is_valid:
        return poly
    return target


def choose(layout, number):
    """Pick separated silhouettes, preferring types that have no example yet."""
    n = len(layout.targets)
    if n < 3 or number < 1:
        return ()
    pitch = np.sqrt(layout.area / n)
    lo, hi = np.array(layout.domain.bounds).reshape(2, 2)
    free = layout.domain.buffer(-max(0.09 * pitch, 4.55))
    valid = sh.covers(free, layout.targets)
    scale = sh.area(layout.targets) / (pitch * pitch)
    taken = []
    same = np.array(layout.types if layout.types else [0] * n)
    distances = np.minimum(1.65, sh.distance(layout.targets, layout.domain.boundary) / pitch + 1)
    rng = np.random.default_rng(42)
    noise = rng.random(n) * 0.38
    for i in range(min(n // 3, number)):
        ids = np.flatnonzero(valid)
        if not ids.size:
            break
        uses = np.bincount(same[taken], minlength=int(same.max() + 1))
        score = distances + 1.6 * scale + noise - uses[same] * 0.48
        if taken:
            score -= 10 * (uses[same] > 0)
        else:
            score -= (
                np.linalg.norm((layout.centers - (lo + 0.39 * (hi - lo))) / pitch, axis=1) * 0.19
            )
        j = int(ids[np.argmax(score[ids])])
        taken.append(j)
        d = sh.distance(layout.targets, layout.targets[j]) / pitch
        closeness = np.linalg.norm(layout.centers - layout.centers[j], axis=1) / pitch
        distances = np.minimum(distances, closeness * 0.3 + 1.35 * d)
        valid &= (d > max(5.0 / pitch, 0.125)) & (closeness > 1.12)
    return tuple(taken)


def shape_core(labels, count, radius):
    out = np.zeros_like(labels, dtype=bool)
    for i, cut in enumerate(find_objects(labels + 1, max_label=count)):
        if cut is None:
            raise ValueError(f"No centre in piece {i + 1}")
        select = np.pad((labels[cut] == i).astype(np.uint8), 1)
        dist = cv2.distanceTransform(select, cv2.DIST_L2, 5)
        body = dist > min(0.82 * float(dist.max()), radius)
        n, g, area, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=4)
        if n > 2:
            body = g == (1 + np.argmax(area[1:, cv2.CC_STAT_AREA]))
        out[cut] |= body[1:-1, 1:-1]
    return out


def extend(labels, count, r, inside, free):
    # Unlabelled pockets must grow from an existing, connected part of the free core.
    core = shape_core(labels, count, r) & free
    # Roots never include locked labels.
    core[np.isin(labels, np.unique(labels[inside & ~free]))] = False
    distance = cv2.distanceTransform(np.pad(free.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    claim = distance > max(r - 0.94, 0.9)
    # First fill the wide centre of narrow corridors. Never jump across a mark.
    owners = np.where(core, labels + 1, 0).astype(np.float32)
    # Introduce only whole balls of material not already pressed against another root.
    solid = claim & ~core
    d = distance_transform_edt(~core)
    room = solid & (d > 1.92 * r)
    for _ in range(90):
        nxt = cv2.dilate(owners, np.ones((3, 3), np.uint8))
        anynew = (owners == 0) & (nxt != 0) & claim
        if not anynew.any():
            break
        owners[anynew] = nxt[anynew]
    use = (owners > 0) & room
    labels[use] = owners[use].astype(np.int32) - 1
    core |= use
    near = distance_transform_edt(~core, return_indices=True, return_distances=False)
    todo = free & ~core
    labels[todo] = labels[tuple(p[todo] for p in near)]
    return labels


def preserve(layout, labels, step, locked, anchors, neck, smooth):
    n = len(layout.targets)
    pitch = np.sqrt(layout.area / n)
    inside = labels >= 0
    free = (locked < 0) & inside
    labels = labels.copy()
    radius = min(neck, 0.10 * pitch) / np.mean(step)
    for _ in range(2):
        labels = extend(labels, n, radius, inside, free)
        labels[locked >= 0] = locked[locked >= 0]
    faces, region = trace(labels, n, step, sigma=pitch / step.mean() * smooth, anchors=anchors)
    board = Board(faces, layout.targets, layout.openings, layout.names, region)
    board.audit()
    return board


def _rubber(layout, panel, values, ids, diameter, neck, smooth):
    # Exclude pinned bids. Give every pixel beneath their masks an ordinary
    # fallback score so that releasing a point never leaves a gap.
    without = [np.full_like(a, -np.inf) if i in ids else a for i, a in enumerate(values)]
    labels, step, locked = contest(layout, panel, without)
    inside = labels >= 0
    for i in ids:
        poly = breathe(layout.targets[i], diameter)
        use = _render(poly, labels.shape, step)[0] > 0
        if np.any((locked >= 0) & use):
            raise ValueError("Selected figures touch")
        locked[use] = i
    locked[~inside] = -1
    labels[locked >= 0] = locked[locked >= 0]
    return preserve(layout, labels, step, locked, ids, neck, smooth)


def illustrated(layout, model, number):
    """Select by width violations, distinct drawings retained, then overlap.

    Try a small clearance adjustment first. If two drawings still compete for
    the same material, relax more of their outlines. Always check final faces.
    """
    anchors = choose(layout, number)
    panel = Atlas(layout)
    values = list(bids(panel, model, layout))
    best = None
    last = None

    def score(board, ids):
        weak = int((~width_mask(board.faces)).sum())
        if ids:
            q = list(ids)
            p, t = board.faces[q], board.targets[q]
            common = sh.area(sh.intersection(p, t))
            iou = common / (sh.area(p) + sh.area(t) - common)
            shown = tuple(k for k, value in zip(ids, iou) if value >= 0.72)
            quality = float(iou.mean())
        else:
            shown, quality = (), 0.0
        kinds = len({layout.types[k] for k in shown}) if layout.types else len(shown)
        return (weak, -kinds, -len(shown), -quality), board, shown

    pitch = panel.pitch
    if anchors:
        for diameter, neck, smooth in [
            (4.55, 1.98, 0.047),
            (5.15, 2.18, 0.042),
            (4.78, 1.94, 0.035),
        ]:
            try:
                board = _rubber(
                    layout, panel, values, anchors, min(diameter, 0.225 * pitch), neck, smooth
                )
                candidate = score(board, anchors)
            except (ValueError, sh.errors.GEOSException) as exc:
                last = exc
                continue
            if best is None or candidate[0] < best[0]:
                best = candidate
            if not best[0][0] and len(best[2]) == len(anchors):
                return best[1:]
        if best and best[0][0] == 0:
            return best[1:]

    # Retain legibility where possible even on unusually narrow silhouettes.
    for ids in (anchors, ()) if anchors else ((),):
        try:
            labels, step, lock = contest(layout, panel, values, ids)
        except ValueError as exc:
            last = exc
            continue
        for radius, soften in [(1.84, False), (1.96, True), (2.20, True)]:
            try:
                board = project(layout, labels, step, lock, ids, neck=radius, soften=soften)
                candidate = score(board, ids)
            except (ValueError, sh.errors.GEOSException) as exc:
                last = exc
                continue
            if best is None or candidate[0] < best[0]:
                best = candidate
            if not best[0][0] and len(best[2]) == len(ids):
                return best[1:]
        if best and best[0][0] == 0:
            return best[1:]
    if best is None:
        raise ValueError(f"Try another layout or thicker marks. {last}")
    return best[1:]
