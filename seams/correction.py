"""A guarded two-face move for unfinished transfers.

An optional postprocessor for any partition. All evidence comes from the
requested openings and the current faces. Movements preserve the union of
the pair. No other piece loses material. The full edit batch is rolled back
if a fresh SVG readback fails to preserve every prior success.
"""

from collections import Counter

import numpy as np
import shapely as sh

from .board import Board, audit, masks
from .guard import Limits, sound
from .metrics import allocation, width_mask


def read(board, faces):
    from .drawing import export_svg, readback

    _, parts, boundary = readback(export_svg(board, faces), len(faces), like=faces)
    return Board(parts, board.targets, board.openings, board.names, boundary)


def conditions(board):
    f, t = board.faces, board.targets
    ink = sh.area(sh.intersection(f, t)) / sh.area(t)
    share = allocation(board)[0]
    width = width_mask(f)
    return ink, share, width


def passed(owner, ink, share, width):
    donor = share.argmax(1)
    return (share.max(1) >= 0.75) & (ink[owner] >= 0.90) & width[owner] & width[donor]


def adjacent(faces):
    a, b = sh.STRtree(faces).query(faces)
    near = [[] for _ in faces]
    for i, j in zip(a, b):
        if i < j and sh.length(sh.intersection(faces[i], faces[j])) > 1.0:
            near[i].append(j)
            near[j].append(i)
    return near


SHAPES = (
    (1.82, 0.98, 0.08, 1.0),
    (1.75, 0.92, 0.16, 0.65),
    (2.07, 1.03, 0.15, 1.0),
    (1.95, 1.0, 0.22, 0.84),
    (1.73, 0.91, 0.0, 0.62),
)


def offers(q, other):
    u, v = q.path
    er = other.buffer(-1.78, quad_segs=6)
    if er.is_empty:
        return
    approx = sh.shortest_line(sh.Point(v), er)
    w = v if approx is None or approx.is_empty else sh.get_coordinates(approx)[-1]
    if np.linalg.norm(w - v) > 13:
        return
    for option, (base, rel, lag, thin) in enumerate(SHAPES):
        radius = max(base, rel * q.radius)
        tip = u + (v - u) * lag
        if thin == 1:
            t = sh.buffer(sh.LineString([tip, v, w]), radius, quad_segs=8)
        else:
            disks = [
                sh.buffer(sh.Point(x), rad, quad_segs=8)
                for x, rad in [(tip, radius * thin), (v, radius)]
            ]
            t = sh.union(
                sh.union_all(disks).convex_hull,
                sh.buffer(sh.LineString([v, w]), radius, quad_segs=8),
            )
        yield option, t


def _simple(p):
    return p.geom_type == "Polygon" and not p.is_empty and not p.interiors and p.is_valid


def attempt(tube, a, union, forbidden, gap, quota, mark, need, safe, original, limit):
    if tube.intersects(forbidden):
        return "third", None
    left = a.difference(tube)
    if not _simple(left):
        return "split", None
    right = union.difference(left)
    if not _simple(right):
        return "split", None
    if right.intersection(gap).area < quota:
        return "short", None
    if left.intersection(mark).area < need:
        return "ink", None
    if not sound([left, right], Limits()):
        return "width", None
    if (sh.area(sh.intersection(safe, left)) < original).any():
        return "previous", None
    if right.area > limit:
        return "size", None
    if not sh.coverage_is_valid([left, right]):
        return "mismatch", None
    return "pass", (left, right)


def improve(board, *, maxuse=3, rim=True, limit=0.35, fixed=(), record=False):
    """Expand a neighbour into the opening, changing only a shared seam.

    Each receiver has a cumulative area limit relative to its starting
    size. Protected labels can neither give nor take. An export check is
    mandatory even if the caller has already checked the input partition.
    """
    owner = np.array([q.owner for q in board.openings], int)
    before = read(board, board.faces)
    f = board.faces.copy()
    ink, shares, width = conditions(before)
    previous = passed(owner, ink, shares, width)
    window, area = masks(board)
    active = np.flatnonzero((shares.max(1) < 0.75) & (ink[owner] >= 0.90))
    by = adjacent(f)
    sizes = sh.area(f)
    index = sh.STRtree(window)
    out = Counter()
    changes = []
    for k in active[np.argsort(-shares[active].max(1), kind="stable")]:
        i = owner[k]
        if i in fixed or shares[k].max() >= 0.75:
            continue
        mouth = sh.Point(board.openings[k].path[-1])
        neighbours = sorted(by[i], key=lambda j: f[j].distance(window[k]) - 5 * shares[k, j])
        for j in neighbours[:maxuse]:
            if j in fixed or mouth.distance(f[j]) > 10:
                continue
            pair = [i, j]
            union = sh.coverage_union_all(f[pair])
            needed = 0.75005 * area[k]
            if union.geom_type != "Polygon" or sh.intersection(union, window[k]).area < needed:
                continue
            forbidden = union.boundary
            if rim:
                forbidden = sh.difference(forbidden, board.domain.boundary)
            protect = shares[:, i] >= 0.75
            target = board.targets[i]
            edited = False
            for option, tube in offers(board.openings[k], f[j]):
                code, new = attempt(
                    tube,
                    f[i],
                    union,
                    forbidden,
                    window[k],
                    needed,
                    target,
                    0.90005 * target.area,
                    window[protect],
                    0.75 * area[protect],
                    (1.0 + limit) * sizes[j],
                )
                out[code] += 1
                if new is None:
                    continue
                f[pair] = new
                affected = index.query(union)
                for role in pair:
                    cover = sh.area(sh.intersection(window[affected], f[role]))
                    shares[affected, role] = np.where(
                        owner[affected] == role, 0.0, cover / area[affected]
                    )
                if record:
                    changes.append((int(k), int(i), int(j), option))
                edited = True
                break
            if edited:
                break
    info = dict(tried=sum(out.values()), changed=out["pass"], added=0, rollback=False)
    if record:
        info.update(moves=changes, reasons=dict(out))
    if not out["pass"]:
        return board.faces, info
    try:
        audit(f, board.domain)
        final = read(board, f)
        now = conditions(final)
        achieved = passed(owner, *now)
        # Re-evaluate the exact downstream condition, including both widths.
        if (
            (previous & ~achieved).any()
            or (width & ~now[2]).any()
            or achieved.sum() <= previous.sum()
        ):
            raise ValueError("An apparent improvement did not survive tracing")
        info["added"] = int(achieved.sum() - previous.sum())
    except (ValueError, sh.errors.GEOSException) as exc:
        info.update(changed=0, rollback=True, why=str(exc))
        return board.faces, info
    return f, info
