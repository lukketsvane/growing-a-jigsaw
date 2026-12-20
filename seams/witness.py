"""Find minimal free groups over the entire circle, on each nested board."""

import math
from collections import defaultdict

import numpy as np
import shapely as sh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .slide import TAU, TOL, contacts, intervals, outlines


def ranges(faces, kerf, travel):
    post, parts = outlines(faces, kerf)
    a, b = sh.STRtree(post).query(post, predicate="dwithin", distance=travel + TOL)
    return {
        (i, j): intervals(contacts(parts[i], parts[j], travel), travel)
        for i, j in zip(a, b)
        if i < j
    }


def components(pairs, ids, certificate=False):
    """Deduplicate opposite bearings. The transposed graph has the same SCCs."""
    n = len(ids)
    labels = np.full(int(np.max(ids)) + 1, -1, int)
    labels[ids] = np.arange(n)
    pairs = {k: v for k, v in pairs.items() if max(k) < len(labels) and min(labels[list(k)]) >= 0}
    keys = np.array(list(pairs)).reshape(-1, 2)
    if not len(keys):
        return {(int(i),): 360.0 for i in ids}
    half = math.pi
    ev = np.unique(np.r_[[0, half], np.concatenate([v.ravel() for v in pairs.values()]) % half])
    mid, leng = (ev[1:] + ev[:-1]) * 0.5, np.diff(ev)
    choose = leng > TOL
    mid, leng = mid[choose], leng[choose]
    out = defaultdict(float)
    witness = defaultdict(list)
    x = np.r_[mid, mid + half]
    meet = np.zeros((len(keys), len(x)), bool)
    for r, segments in enumerate(pairs.values()):
        for lo, hi in segments:
            meet[r] |= (lo <= x) & (x <= hi)
    source, target = labels[np.r_[keys, keys[:, ::-1]]].T
    for hit, delta, angle in zip(np.vstack(np.hsplit(meet, 2)).T, leng, mid):
        src, dest = source[hit], target[hit]
        matrix = csr_matrix((np.ones(len(src), np.uint8), (src, dest)), shape=(n, n))
        count, group = connected_components(matrix, directed=True, connection="strong")
        if count == 1:
            continue
        cross = group[src] != group[dest]
        sinks = np.zeros(count, bool)
        sources = sinks.copy()
        sinks[group[src[cross]]] = True
        sources[group[dest[cross]]] = True
        for g in np.flatnonzero(~(sinks & sources)):
            k = ids[group == g]
            flip = len(k) > n / 2
            if flip:
                k = ids[group != g]
            key = tuple(map(int, k))
            for backward in [False, True]:
                if (sources if backward else sinks)[g]:
                    continue
                theta = angle + math.pi * int(backward ^ flip)
                witness[key].append((theta, delta))
                out[key] += math.degrees(delta)
    if certificate:
        return witness
    return dict(sorted(out.items(), key=lambda z: (len(z[0]), -z[1])))


def inspect(faces, groups, kerf=0.25, travel=0.50):
    a = ranges(faces, kerf, travel)
    return [
        components(a, np.arange(len(groups))),
        *[components(a, np.flatnonzero(groups == k)) for k in sorted(set(groups)) if k > 0],
    ]


def crossing(faces, groups, kerf=0.25, travel=0.50):
    """Charge an interface only for directions in which it could stop a free set."""
    active = ranges(faces, kerf, travel)
    tasks = [
        np.flatnonzero(groups == g) for g in np.unique(groups) if np.count_nonzero(groups == g) > 1
    ] + [np.arange(len(groups))]
    scores = defaultdict(list)
    leaks = []
    for ids in tasks:
        ws = components(active, ids, True)
        leaks.append(ws)
        tagged = np.zeros(len(groups), bool)
        tagged[ids] = True
        for items, events in ws.items():
            angles, total = np.asarray(events).T
            member = np.zeros(len(groups), bool)
            member[list(items)] = True
            for i, j in active:
                if tagged[i] and tagged[j] and member[i] != member[j]:
                    scores[(i, j)].append(((angles + math.pi * int(member[j])) % TAU, total))
    return (
        active,
        {ij: np.vstack([np.column_stack(z) for z in v]) for ij, v in scores.items()},
        leaks,
    )


def gain(sectors, new):
    a, d = sectors.T
    covered = np.zeros(len(a), bool)
    for l, r in new:
        covered |= (l <= a) & (a <= r)
    return float(d[covered].sum())


def lost(old, new):
    if not len(new):
        return TAU
    a, b = old.T
    x, y = new.T[:, None, :]
    return (
        np.sum(b - a) - np.maximum(0.0, np.minimum(b[:, None], y) - np.maximum(a[:, None], x)).sum()
    )


def candidates(path, rng, effort):
    from .fasten import shape
    from .moves import _left, _unit

    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    total = s[-1]
    if total < 4.2:
        return
    opts = []
    for length in (9.6, 13.0, 7.1, 5.4, 16.0, 19.0, 23.0):
        if length > total + 1.4:
            continue
        for lo in np.linspace(
            0, max(total - length, 0.0), max(2, min(19, round(total - length) + 2))
        ):
            i = int(np.searchsorted(s, lo, side="right")) - 1
            j = min(len(s) - 1, int(np.searchsorted(s, lo + length)))
            p, q = path[i], path[j]
            h = np.linalg.norm(q - p) * 0.5
            if h < 2.1:
                continue
            u = _unit(q - p)
            lift = (path[i : j + 1] - p) @ _left(u)
            grade = (
                0.30 * abs(2 * h - 9.9)
                + 0.51 * np.abs(lift).max()
                + 0.04 * abs(s[i] + s[j] - total)
            )
            opts.append((grade + rng.uniform(0.0, 0.21), i, j, (p + q) * 0.5, u, h))
    opts.sort(key=lambda t: t[0])
    use = []
    for z in opts:
        if all(np.linalg.norm(z[3] - x[3]) > 1.3 or abs(z[5] - x[5]) > 0.94 for x in use):
            use.append(z)
    use = use[:effort] + use[effort :: max(2, len(use) // 6)][: min(6, effort)]
    for slot in use:
        _, i, j, c, e, h = slot
        # Narrow the shoulders or lean the stem so the tab can turn in a tight spot.
        if h >= 3.29:
            for depth, width, slant in [
                (0.78, 0.89, 0.06),
                (0.91, 0.935, -0.34),
                (0.89, 0.94, 0.33),
                (1.02, 1.02, 0.04),
                (0.85, 0.91, -0.6),
                (0.85, 0.91, 0.60),
            ]:
                for side in (-1.0, 1.0):
                    yield i, j, shape(path, slot, 0, side, slant, depth, width)
        # A partial return can remove the last open angular sector.
        from .branches import _curve

        for f, span in (
            (1.0, 1.0),
            (-1.0, 1.0),
            (1.0, 0.72),
            (-1.0, 0.72),
            (1.0, 1.4),
            (-1.0, 1.4),
        ):
            spread = min(2.0, h * 0.65)
            x, y = _curve(
                [
                    [-h, 0.0],
                    [-spread, 0.0],
                    [-spread, 0.28],
                    [-spread, 0.99],
                    [-spread, 1.54],
                    [-spread - 0.65, 2.1],
                    [-spread - 0.65, 2.65],
                    [-spread - 0.65, 4.7],
                    [0.63, 4.66],
                    [1.68, 3.8],
                    [3.0, 2.8],
                    [0.74, 0.0],
                    [h, 0.0],
                ]
            ).T
            x *= f
            t = x[:, None] * e
            for side in [-1, 1]:
                v = c + t + (span * side * y)[:, None] * _left(e)
                if f < 0:
                    v = v[::-1].copy()
                v[0], v[-1] = path[i], path[j]
                yield i, j, v


def repair(
    board,
    groups,
    pins,
    seed=421,
    kerf=0.25,
    travel=0.50,
    effort=5,
    rounds=6,
    show=None,
    held=0.987,
    allow_cross=False,
):
    from .board import audit, coordinates
    from .guard import Limits, sound
    from .moves import _splice, boundary_index, index_update, shared_runs

    rng = np.random.default_rng(seed)
    f = board.faces.copy()
    base = sh.area(f)
    vertices = [coordinates(p) for p in f]
    index = boundary_index(vertices)
    limits = Limits(kerf_mm=max(kerf, 0.375))
    extra = [Limits(kerf_mm=v) for v in (0.2, 0.225, 0.275, 0.30, 0.325, 0.35)]
    record = []
    tabu = set()
    for iteration in range(rounds):
        active, tasks, witnesses = crossing(f, groups, kerf, travel)
        if show:
            show(iteration, "groups", list(map(len, witnesses)), "pairs", len(tasks))
        if not any(witnesses):
            break
        priorities = []
        for (i, j), events in tasks.items():
            if (i, j) in tabu:
                continue
            if held >= 1 and (i in pins or j in pins):
                continue
            if groups[i] != groups[j] and not allow_cross:
                continue
            for other, s, t, path in shared_runs(i, vertices, index):
                if other != j:
                    continue
                length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                if length < 4.5:
                    continue
                weight = (1.0 + events[:, 1].sum()) * min(1.0, length / 15)
                weight *= 0.04 if i in pins or j in pins else 1.0
                weight *= 0.15 if groups[i] != groups[j] else 1.0
                priorities.append((-weight, int(i), int(j), s, t, path))
        touched = set()
        tests = 0
        successes = 0
        for _, i, j, s, t, path in sorted(priorities, key=lambda a: a[0]):
            if i in touched or j in touched:
                continue
            tasks_now = tasks[(i, j)]
            if tasks_now[:, 1].sum() < 1.0e-7:
                continue
            score = 0.0
            best = None
            for a, b, arc in candidates(path, rng, effort):
                tests += 1
                u = _splice(vertices[i], s + a, b - a, arc)
                v = _splice(vertices[j], t - b + 1, b - a, arc[::-1])
                obj = np.array([sh.Polygon(u), sh.Polygon(v)], object)
                if not (sh.is_valid(obj).all() and sh.is_ccw(sh.get_exterior_ring(obj)).all()):
                    continue
                if np.any(sh.area(obj) < 0.61 * base[[i, j]]):
                    continue
                if not sound(obj, limits) or not sound(obj, Limits()):
                    continue
                if any(
                    k in pins
                    and w.symmetric_difference(board.faces[k]).area > (1.0 - held) * base[k]
                    for k, w in zip((i, j), obj)
                ):
                    continue
                _, (l, r) = outlines(obj, kerf)
                now = intervals(contacts(l, r, travel), travel)
                inc = gain(tasks_now, now)
                if inc <= score or lost(active[i, j], now) > 1.0e-8:
                    continue
                if not all(sound(obj, q) for q in extra):
                    continue
                best = (u, v, obj, now)
                score = inc
                if inc >= tasks_now[:, 1].sum() - 1.0e-8:
                    break
            if best is None:
                tabu.add((i, j))
                continue
            u, v, obj, now = best
            index_update(index, vertices, i, u)
            index_update(index, vertices, j, v)
            touched.update((i, j))
            f[[i, j]] = obj
            record.append([iteration, i, j, float(math.degrees(score))])
            successes += 1
            # Re-evaluate the exact circle after each batch.
            if successes >= 10:
                break
        if show:
            show("attempted", tests, "accepted", successes)
        if successes == 0:
            break
        audit(f, board.domain)
    return f, record
