"""Search for local interlocks with a measured angular stop at finite kerf."""

from dataclasses import dataclass

import numpy as np
import shapely as sh

from .board import audit, coordinates
from .branches import _curve
from .guard import Limits, sound
from .moves import _left, _splice, _unit, boundary_index, index_update, shared_runs
from .slide import TAU, contacts, intervals, outlines

# Millimetres. Values along the shoulders deliberately run backwards.
_SPOON = [
    [-5.0, 0.0],
    [-3.4, 0.0],
    [-2.0, -0.10],
    [-2.0, 0.95],
    [-2.0, 1.95],
    [-3.95, 1.90],
    [-3.95, 4.35],
    [-3.95, 6.70],
    [-1.95, 7.85],
    [0.50, 7.85],
    [2.78, 7.85],
    [4.12, 6.56],
    [4.12, 4.45],
    [4.12, 2.1],
    [2.0, 2.08],
    [2.0, 0.95],
    [2.0, -0.10],
    [3.62, 0.0],
    [5.0, 0.0],
]
_CURL = [
    [-5.0, 0.0],
    [-3.10, 0.0],
    [-2.0, -0.2],
    [-2.0, 1.28],
    [-2.0, 2.4],
    [-5.66, 2.36],
    [-5.66, 5.15],
    [-5.66, 6.96],
    [-4.45, 7.73],
    [-2.6, 7.73],
    [0.49, 7.73],
    [4.78, 5.68],
    [4.78, 3.54],
    [4.78, 1.91],
    [2.0, 2.38],
    [2.0, 1.05],
    [2.0, -0.03],
    [3.62, 0.0],
    [5.0, 0.0],
]
_PROFILES = [_curve(c) for c in (_SPOON, _CURL)]


def span(curve, length, start):
    p, q = curve[[0, -1]]
    e = _unit(q - p)
    h = np.linalg.norm(q - p) / 2.0
    if h < 3.64:
        return None
    d = (curve - p) @ _left(e)
    g = np.abs(d - d.mean()).max()
    if g > h * 0.59:
        return None
    return g + 0.18 * abs(length - 10.0), p, q, e, h


def windows(x):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    out = []
    for length in (10.4, 8.75, 13.4, 7.8):
        if s[-1] < length - 0.3:
            continue
        for a in np.linspace(0, max(s[-1] - length, 0), min(17, max(2, round(s[-1] - length)))):
            i = int(np.searchsorted(s, a, side="right")) - 1
            j = min(int(np.searchsorted(s, a + length)), len(x) - 1)
            p = span(x[i : j + 1], s[j] - s[i], a)
            if p is None:
                continue
            val, l, r, e, h = p
            penalty = 0.11 * abs(0.5 - (a + 0.5 * length) / s[-1]) + 0.18 * max(
                0.0, 2.0 - min(a, s[-1] - length - a)
            )
            out.append((val + penalty, i, j, (l + r) * 0.5, e, h))
    out.sort(key=lambda t: t[0])
    unique = []
    for row in out:
        if all(np.linalg.norm(row[3] - q[3]) > 1.91 or abs(row[-1] - q[-1]) > 0.7 for q in unique):
            unique.append(row)
        if len(unique) > 10:
            break
    return unique


def shape(curve, slot, kind, sign, skew, depth, width):
    _, i, j, c, e, h = slot
    x, y = _PROFILES[kind].T
    if skew < 0:
        x = -x[::-1]
        y = y[::-1]
    u = x * width + skew * y * (y / 7.8)
    d = h - 5 * width
    u += np.sign(x) * d * (np.maximum(0, (np.abs(x) - 2) / 3.0)) ** 2 * np.maximum(0.0, 1.0 - y)
    v = sign * y * depth
    arc = c + u[:, None] * e + v[:, None] * _left(e)
    arc[0] = curve[i]
    arc[-1] = curve[j]
    return arc


def coverage(pieces, kerf=0.25, travel=0.5):
    _, (a, b) = outlines(pieces, kerf)
    arcs = intervals(contacts(a, b, travel), travel)
    return float((arcs[:, 1] - arcs[:, 0]).sum() / TAU)


@dataclass
class Proposal:
    i: int
    j: int
    line: np.ndarray
    slots: list


def edge_list(faces, anchors, groups):
    vertices = [coordinates(p) for p in faces]
    index = boundary_index(vertices)
    for i in range(len(faces)):
        if i in anchors:
            continue
        for j, _, _, line in shared_runs(i, vertices, index):
            if j <= i or j in anchors or groups[j] != groups[i]:
                continue
            if len(line) < 2:
                continue
            slots = windows(line)
            if slots:
                yield Proposal(i, j, line, slots)


def close_contacts(
    board, groups, anchors, seed=41, effort=5, maximum=3, width=0.25, travel=0.5, focus=None
):
    """Splice both sides transactionally. Reject self-intersection or a weak neck."""
    rng = np.random.default_rng(seed)
    faces = board.faces.copy()
    vertices = [coordinates(p) for p in faces]
    index = boundary_index(vertices)
    choices = list(edge_list(faces, anchors, groups))
    seen = set()
    counts = np.zeros(len(faces), int)
    ok = Limits(kerf_mm=max(0.375, width))
    attempts = 0
    area = sh.area(faces)
    for level in range(1, maximum + 1):
        priorities = [
            p.slots[0][0] + rng.uniform(0.0, 0.32) + 0.01 * max(counts[[p.i, p.j]]) for p in choices
        ]
        for k in np.argsort(priorities):
            item = choices[k]
            i, j = item.i, item.j
            if focus is not None and not (i in focus or j in focus):
                continue
            if min(counts[i], counts[j]) >= level or max(counts[i], counts[j]) >= maximum:
                continue
            if (i, j) in seen:
                continue
            seen.add((i, j))
            if coverage(faces[[i, j]], width, travel) > 1.0 - 1e-10:
                continue
            curve = item.line
            s = index[tuple(curve[0]), tuple(curve[1])][1]
            t = index[tuple(curve[1]), tuple(curve[0])][1]
            accepted = False
            for slot in item.slots[:effort]:
                _, a, b, c, e, h = slot
                sign = rng.choice([-1.0, 1.0])
                for kind, depth, scale, skew in [
                    (
                        int(rng.random() < 0.30),
                        rng.uniform(0.93, 1.22),
                        rng.uniform(0.94, 1.085),
                        rng.uniform(-0.45, 0.45),
                    ),
                    (0, 0.84, 0.945, rng.uniform(-0.16, 0.16)),
                    (0, 0.748, 0.90, 0.04),
                ]:
                    for side in (sign, -sign):
                        arc = shape(curve, slot, kind, side, skew, depth, scale)
                        u = _splice(vertices[i], s + a, b - a, arc)
                        v = _splice(vertices[j], t - b + 1, b - a, arc[::-1])
                        obj = np.array([sh.Polygon(u), sh.Polygon(v)], object)
                        attempts += 1
                        if not (
                            sh.is_valid(obj).all() and sh.is_ccw(sh.get_exterior_ring(obj)).all()
                        ):
                            continue
                        if np.any(sh.area(obj) < 0.61 * area[[i, j]]):
                            continue
                        if not sound(obj, ok) or not sound(obj, Limits()):
                            continue
                        if coverage(obj, width, travel) < 1.0 - 1e-10:
                            continue
                        index_update(index, vertices, i, u)
                        index_update(index, vertices, j, v)
                        faces[[i, j]] = obj
                        counts[[i, j]] += 1
                        accepted = True
                        break
                    if accepted:
                        break
                if accepted:
                    break
    audit(faces, board.domain)
    return faces, {
        "offers": len(choices),
        "trials": attempts,
        "joints": int(sum(counts) // 2),
        "involved": int((counts > 0).sum()),
    }
