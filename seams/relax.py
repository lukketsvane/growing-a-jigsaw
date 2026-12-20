"""Move one common contour graph, including both banks of every narrow channel."""

from collections import Counter

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from .board import audit, coordinates


def arcs(faces):
    """Split every ring at graph junctions, returning each directed run once."""
    verts = [coordinates(f) for f in faces]
    count = Counter(tuple(p) for x in verts for p in x)
    outer = sh.coverage_union_all(faces)
    count.update(map(tuple, coordinates(outer)))
    ports = [k for k, n in count.items() if n > 2]
    node = {k: i for i, k in enumerate(ports)}
    paths = []
    for q in verts:
        cuts = [i for i, p in enumerate(q) if tuple(p) in node]
        if len(cuts) < 2:
            raise ValueError("Each face needs two junctions")
        chains = []
        for i, j in zip(cuts, cuts[1:] + [cuts[0] + len(q)]):
            chains.append(q[np.arange(i, j + 1) % len(q)])
        paths.append(chains)
    return ports, node, paths


def graph(faces, spacing):
    ports, node, pieces = arcs(faces)
    paths, lookup, rings = [], {}, []
    x = list(ports)
    for chains in pieces:
        ring = []
        for line in chains:
            key = line.tobytes()
            if key in lookup:
                i = lookup.pop(key)
                path = paths[i][::-1]
            else:
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                t = np.linspace(0, d[-1], 1 + max(2, round(d[-1] / spacing)))
                pts = np.column_stack([np.interp(t, d, a) for a in line.T])
                a, b = node[tuple(line[0])], node[tuple(line[-1])]
                path = np.r_[a, np.arange(len(x), len(x) + len(pts) - 2), b]
                x.extend(pts[1:-1])
                lookup[line[::-1].tobytes()] = len(paths)
                paths.append(path)
            ring.append(path[:-1])
        rings.append(np.concatenate(ring))
    exterior = np.zeros(len(x), bool)
    for i in lookup.values():
        exterior[paths[i]] = True
    return np.array(x), rings, paths, exterior


def rebuild(x, rings):
    polygons = np.asarray([sh.Polygon(x[r]) for r in rings], object)
    if not sh.coverage_is_valid(polygons):
        raise ValueError("A narrow bridge folded")
    domain = sh.coverage_union_all(polygons)
    if domain.geom_type != "Polygon" or domain.interiors:
        raise ValueError("Unexpected holes")
    audit(polygons, domain)
    return polygons, domain


def relax(faces, diameter=4.5, steps=24, spacing=0.69, strength=0.19):
    """Repel remote samples of the same ring. Share displacement across owners."""
    x, rings, paths, outer = graph(faces, spacing)
    old = x.copy()
    idx = np.concatenate(rings)
    tag = np.repeat(np.arange(len(rings)), list(map(len, rings)))
    next_id = np.concatenate([np.roll(r, -1) for r in rings])
    n = len(x)
    a, b, c = np.concatenate([np.column_stack((p[:-2], p[1:-1], p[2:])) for p in paths], axis=0).T
    start = np.r_[0, np.cumsum(list(map(len, rings)))]
    for _ in range(steps):
        dl = np.linalg.norm(x[idx] - x[next_id], axis=1)
        s = np.r_[0, np.cumsum(dl)]
        length = np.diff(s[start])
        i, j = (
            cKDTree(np.column_stack([x[idx], tag * diameter * 1.1]))
            .query_pairs(diameter, output_type="ndarray")
            .T
        )
        delta = np.abs(s[j] - s[i])
        far = np.minimum(delta, length[tag[i]] - delta) > 1.42 * diameter
        i, j = idx[i[far]], idx[j[far]]
        v = x[i] - x[j]
        d = np.linalg.norm(v, axis=1).clip(1e-8)
        gain = (diameter - d) / diameter
        u = v * (gain**2 * diameter / d)[:, None]
        mass = np.bincount(i, gain, n) + np.bincount(j, gain, n)
        force = np.column_stack([np.bincount(i, q, n) - np.bincount(j, q, n) for q in u.T])
        force = force / (mass + 0.05)[:, None]
        for k in range(3):
            force[b] = 0.50 * force[b] + 0.25 * (force[a] + force[c])
        shift = 0.57 * force + 0.047 * (old - x)
        shift[b] += strength * ((x[a] + x[c]) * 0.5 - x[b])
        shift[outer] *= 0.35
        shift /= np.maximum(1.0, np.linalg.norm(shift, axis=1) / 0.29)[:, None]
        x += shift
    return rebuild(x, rings)
