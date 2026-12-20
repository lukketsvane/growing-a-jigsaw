"""Join shared edges with a pair of curving fingers or a single returning hook."""

import math
from collections import Counter

import numpy as np
import shapely as sh

from .board import audit, coordinates, masks
from .guard import Limits, sound
from .metrics import allocation
from .moves import _left, _splice, _unit, boundary_index, index_update, shared_runs

# Each adjacent group of four points is a cubic with a shared endpoint.
_TWIN = [
    [-1.0, 0.0],
    [-0.75, 0.0],
    [-0.65, 0.05],
    [-0.65, 0.25],
    [-0.65, 0.51],
    [-0.90, 0.64],
    [-0.88, 0.98],
    [-0.86, 1.23],
    [-0.64, 1.33],
    [-0.45, 1.33],
    [-0.18, 1.33],
    [-0.04, 1.14],
    [-0.04, 0.91],
    [-0.04, 0.74],
    [-0.13, 0.57],
    [-0.13, 0.38],
    [-0.13, 0.22],
    [-0.045, 0.12],
    [0.0, 0.0],
]
_TWIN += [[-x, -y] for x, y in _TWIN[-2::-1]]
_SINGLE = [
    [-1.0, 0.0],
    [-0.53, 0.0],
    [-0.34, 0.03],
    [-0.34, 0.32],
    [-0.34, 0.56],
    [-0.57, 0.81],
    [-0.57, 1.15],
    [-0.57, 1.47],
    [-0.38, 1.69],
    [-0.04, 1.69],
    [0.29, 1.69],
    [0.56, 1.45],
    [0.56, 1.13],
    [0.56, 0.82],
    [0.32, 0.51],
    [0.32, 0.29],
    [0.32, 0.09],
    [0.49, 0.0],
    [1.0, 0.0],
]
_HOOK = [
    [-1.0, 0.0],
    [-0.49, 0.0],
    [-0.35, 0.02],
    [-0.35, 0.36],
    [-0.35, 0.69],
    [-0.54, 0.79],
    [-0.71, 0.87],
    [-0.92, 0.97],
    [-1.18, 1.03],
    [-1.18, 1.33],
    [-1.18, 1.57],
    [-1.0, 1.72],
    [-0.72, 1.72],
    [-0.06, 1.72],
    [0.27, 1.09],
    [0.32, 0.42],
    [0.35, 0.11],
    [0.46, 0.0],
    [1.0, 0.0],
]
_T = np.linspace(0, 1, 7, endpoint=False)[:, None]
_BEZ = np.hstack([(1 - _T) ** 3, 3 * (1 - _T) ** 2 * _T, 3 * (1 - _T) * _T**2, _T**3])


def _curve(controls):
    return np.vstack(
        [
            *(_BEZ @ np.array(controls[i : i + 4]) for i in range(0, len(controls) - 1, 3)),
            controls[-1],
        ]
    )


_PROFILES = [_curve(q).T for q in [_SINGLE, _TWIN, _HOOK]]


def windows(path, pitch, rng):
    s = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    length = s[-1]
    if length < 12.0:
        return []
    ans = []
    for f in (0.30, 0.225, 0.158):
        r = min(max(f * pitch, 6.45), length * 0.484)
        if ans and abs(r - ans[-1][-1]) < 0.9:
            continue
        if r < 6.05:
            continue
        candidate = []
        for c in np.linspace(r, length - r, min(11, 2 + round(length / r))):
            a = c - r
            b = c + r
            p = np.column_stack([np.interp(np.linspace(a, b, 13), s, x) for x in path.T])
            w = np.linalg.norm(p[-1] - p[0])
            if w < 1.6 * r or w < 11.95:
                continue
            e = _unit(p[-1] - p[0])
            wiggle = np.max(np.abs((p - p[0]) @ _left(e))) / w
            grade = wiggle + 0.035 * abs(c / length - 0.5) + rng.uniform(0.0, 0.04)
            candidate.append((grade, s, p, a, b, r))
        if candidate:
            candidate.sort(key=lambda t: t[0])
            ans.append(candidate[0])
            for entry in candidate[1:]:
                if abs(entry[3] - candidate[0][3]) >= 1.15 * r:
                    ans.append(entry)
                    break
    return ans


def form(path, window, kind, sign, skew, drift, reach):
    _, s, sample, a, b, _r = window
    p, q = sample[[0, -1]]
    mid = (p + q) * 0.5
    e = _unit(q - p)
    half = np.linalg.norm(q - p) * 0.5
    x, y = _PROFILES[kind]
    if kind == 2 and skew < 0:
        x = -x[::-1]
        y = y[::-1]
    v = y * (reach * (1.0 + 0.14 * x))
    u = x + skew * v + drift * v**2
    pts = mid + half * (u[:, None] * e + (sign * v)[:, None] * _left(e))
    # Blend end directions at the shoulders.
    t = np.linspace(0, 1, len(v))
    pts += half * (u + 1)[:, None] * (_unit(sample[1] - p) - e) * np.exp(-110 * t**2)[:, None]
    pts += (
        half * (1 - u)[:, None] * (_unit(sample[-2] - q) + e) * np.exp(-110 * (1 - t) ** 2)[:, None]
    )
    pts[0] = p
    pts[-1] = q
    i = max(0, int(np.searchsorted(s, a, side="right")) - 1)
    j = min(len(s) - 1, int(np.searchsorted(s, b)))
    if np.linalg.norm(path[i] - p) > 0.05:
        pts = np.vstack([path[i], pts])
    if np.linalg.norm(path[j] - q) > 0.05:
        pts = np.vstack([pts, path[j]])
    pts[0] = path[i]
    pts[-1] = path[j]
    return i, j, pts


def branch(board, faces=None, anchors=(), seed=9, maximum=7, loss=0.14, effort=5, spread=0.77, groups=None):
    """Keep the highlighted drawings fixed. Test both sides of every replacement."""
    rng = np.random.default_rng(seed)
    faces = board.faces.copy() if faces is None else faces.copy()
    pitch = math.sqrt(board.domain.area / len(faces))
    vertices = [coordinates(p) for p in faces]
    index = boundary_index(vertices)
    options = []
    for i in range(len(faces)):
        if i in anchors:
            continue
        for j, _, _, curve in shared_runs(i, vertices, index):
            if j <= i or j in anchors or (groups is not None and groups[i] != groups[j]):
                continue
            offers = windows(curve, pitch * spread, rng)
            if offers:
                choices = offers[0][0] / 2 + rng.random() * 0.06 - 0.008 * offers[0][-1]
                options.append((choices, i, j, curve, offers))
    wins, _ = allocation(board, faces)
    window, area = masks(board)
    protected = [np.flatnonzero(row >= 0.75) for row in wins.T]
    common = sh.area(sh.intersection(faces, board.targets))
    initial = common / (sh.area(faces) + sh.area(board.targets) - common)
    degrees = Counter()
    pairs = set()
    results = Counter()
    for priority in (True, False):
        for _, i, j, curve, offers in sorted(options, key=lambda o: o[0]):
            if priority and degrees[i] and degrees[j]:
                continue
            if (i, j) in pairs or max(degrees[i], degrees[j]) >= maximum:
                continue
            s = index[tuple(curve[0]), tuple(curve[1])][1]
            t = index[tuple(curve[1]), tuple(curve[0])][1]
            pair = [i, j]
            sign = rng.choice([-1.0, 1.0])
            for offer in offers[:effort]:
                twin = offer[-1] > 8.7 and rng.random() < 0.78
                kind = 1 if twin else (2 if rng.random() < 0.39 else 0)
                skew = rng.uniform(-0.48, 0.48)
                drift = rng.uniform(-0.18, 0.18)
                reach = rng.uniform(0.73, 1.19)
                for side in (sign, -sign):
                    a, b, arc = form(curve, offer, kind, side, skew, drift, reach)
                    u = _splice(vertices[i], s + a, b - a, arc)
                    v = _splice(vertices[j], t - b + 1, b - a, arc[::-1])
                    obj = np.array([sh.Polygon(u), sh.Polygon(v)], object)
                    if not (sh.is_valid(obj).all() and sh.is_ccw(sh.get_exterior_ring(obj)).all()):
                        results["cross"] += 1
                        continue
                    target = board.targets[pair]
                    common = sh.area(sh.intersection(obj, target))
                    iou = common / (sh.area(obj) + sh.area(target) - common)
                    if np.any(iou < initial[pair] - loss):
                        results["fit"] += 1
                        continue
                    if any(
                        (
                            sh.area(sh.intersection(piece, window[protected[k]]))
                            < 0.75 * area[protected[k]]
                        ).any()
                        for k, piece in zip(pair, obj)
                    ):
                        results["loss"] += 1
                        continue
                    if not sound(obj, Limits()):
                        results["width"] += 1
                        continue
                    index_update(index, vertices, i, u)
                    index_update(index, vertices, j, v)
                    faces[pair] = obj
                    degrees[i] += 1
                    degrees[j] += 1
                    pairs.add((i, j))
                    results[("single", "twin", "hook")[kind]] += 1
                    break
                if (i, j) in pairs:
                    break
    audit(faces, board.domain)
    return faces, {
        "joints": len(pairs),
        "joined": len(degrees),
        "fingers": results["single"] + 2 * results["twin"] + results["hook"],
    }
