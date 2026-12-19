"""Place a few legible reference pieces among their growing neighbours."""
import math
import numpy as np
import shapely as sh


def choose(layout, number):
    n = len(layout.targets)
    if n < 3 or number < 1:
        return ()
    pitch = math.sqrt(layout.area/n)
    lo, hi = np.array(layout.domain.bounds).reshape(2, 2)
    aim = np.array([[.21, .29], [.80, .17], [.78, .68], [.31, .82]])
    avoid = np.zeros(n, bool)
    free = layout.domain.buffer(-.032*pitch)
    valid = sh.covers(free, layout.targets)
    scale = sh.area(layout.targets)/(pitch*pitch)
    picked = []
    for i in range(min(n//3, number)):
        if i < len(aim):
            goal = lo+aim[i]*(hi-lo)
            dist = np.linalg.norm(layout.centers-goal, axis=1)/pitch
        else:
            dist = -np.min(np.linalg.norm(layout.centers[:, None]-
                                         layout.centers[picked], axis=2), axis=1)
        eligible = np.where(valid & ~avoid)[0]
        if not len(eligible):
            break
        # Represent a set of different inputs before repeating a shape.
        if layout.types:
            used = {layout.types[q] for q in picked}
            fresh = [k for k in eligible if layout.types[k] not in used]
            if fresh:
                eligible = np.asarray(fresh)
        j = int(eligible[(dist[eligible] - .65*scale[eligible]).argmin()])
        picked.append(j)
        contact = np.linalg.norm(layout.centers-layout.centers[j], axis=1)
        avoid |= contact < 1.37*pitch
        avoid |= sh.distance(layout.targets, layout.targets[j]) < .16*pitch
    return tuple(picked)


def illustrated(layout, model, number):
    """Leave a few near-facsimiles in the illustration, checking both sides.

    First hold their contours. If the opposite side develops a weak finger,
    let both sides yield to the same width operation. Keep the candidate with
    fewest weak pieces, breaking ties by overlap on the highlighted figures.
    The comparative experiments use no pinned pieces or retries.
    """
    from .competition import Atlas, contest, project, bids
    from .metrics import width_mask
    anchors = choose(layout, number)
    panel = Atlas(layout)
    values = list(bids(panel, model, layout))
    best = None
    last = None
    choices = (anchors, ()) if anchors else ((),)
    for ids in choices:
        try:
            labels, step, lock = contest(layout, panel, values, ids)
        except ValueError as exc:
            last = exc
            continue
        options = [(1.84, False), (1.96, True), (2.20, True)]
        for radius, soften in options:
            try:
                board = project(layout, labels, step, lock, ids, neck=radius, soften=soften)
            except ValueError as exc:
                last = exc
                continue
            weak = int((~width_mask(board.faces)).sum())
            # Flag the shapes actually retained. A very thin drawing can
            # lose a limb when projected. It should not be highlighted.
            shown = ()
            similarity = 0.
            if ids:
                q = list(ids)
                p = board.faces[q]
                t = board.targets[q]
                iou = sh.area(sh.intersection(p, t))/sh.area(sh.union(p, t))
                shown = tuple(k for k, score in zip(ids, iou) if score >= .62)
                similarity = float(iou.mean())
            cost = (weak, -len(shown), -similarity)
            if best is None or cost < best[0]:
                best = (cost, board, shown)
            if not weak and len(shown) == len(ids):
                return best[1:]
        if best and best[0][0] == 0:
            return best[1:]
    if best is None:
        raise ValueError(f"Try another layout or thicker marks. {last}")
    return best[1:]
