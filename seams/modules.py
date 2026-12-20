"""One interlocking hexagonal contour with six exchangeable sides."""

import math

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from .board import audit, coordinates
from .branches import _curve
from .relax import arcs


def rotation(i):
    t = (i % 6) * math.pi / 3
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])


def side():
    # A branch and its 180-degree image meet at the side midpoint.
    c = _curve(
        [
            [0.0, 0.0],
            [0.05, 0.0],
            [0.15, 0.06],
            [0.16, -0.02],
            [0.17, -0.10],
            [0.10, -0.12],
            [0.10, -0.205],
            [0.10, -0.324],
            [0.21, -0.37],
            [0.31, -0.34],
            [0.405, -0.313],
            [0.454, -0.200],
            [0.381, -0.135],
            [0.306, -0.079],
            [0.288, -0.042],
            [0.35, 0.007],
            [0.4, 0.055],
            [0.453, -0.005],
            [0.50, 0.0],
        ]
    )
    return np.vstack([c, [1.0, 0.0] - c[-2::-1]])


def sample(row, interval):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(row, axis=0), axis=1))]
    a = np.linspace(0, d[-1], 1 + 2 * round(d[-1] / 2 / interval))
    return np.column_stack([np.interp(a, d, x) for x in row.T])


def location(x, y, r):
    return np.array([1.5 * x, math.sqrt(3) * (y + x * 0.5)]) * r


class Rosette:
    def __init__(self, r=54, spacing=0.39):
        self.r = r
        self.offset = np.array([1.5, 1.5]) * r
        v = sample(side() * r, spacing)
        self.n = len(v) - 1
        self.edge = v
        self.line = np.concatenate([self.run(i)[:-1] for i in range(6)]) + self.offset
        self.domain = sh.Polygon(self.line)
        if not self.domain.is_valid:
            raise ValueError("Invalid contour")
        self.tree = cKDTree(self.line)

    def run(self, i):
        return np.array([self.r, 0.0]) @ rotation(i) + self.edge @ rotation(2 + i)

    def join(self, faces, snap=2.3):
        """Keep graph junctions, returning the coast to the exact master polygon."""
        ports, index, all_arcs = arcs(faces)
        outer = sh.coverage_union_all(faces)
        coast = set(map(tuple, coordinates(outer)))
        tree = cKDTree(self.line)
        direction = {}
        where = {}
        keys = np.array([p for p in ports if p in coast])
        if not len(keys):
            raise ValueError("No junctions on the outline")
        diff, ids = tree.query(keys)
        if len(set(ids)) != len(ids) or diff.max() > snap:
            raise ValueError(f"Projection needs a different layout ({diff.max():.2f} mm)")
        where = {tuple(p): i for p, i in zip(keys, ids)}
        result = []
        z = len(self.line)
        # Keep each interior seam identical on both banks.
        for chains in all_arcs:
            ring = []
            for a in chains:
                l, r = tuple(a[0]), tuple(a[-1])
                if l in where and r in where and all(tuple(u) in coast for u in a):
                    i, j = where[l], where[r]
                    if (j - i) % z > z // 2:
                        raise ValueError("Coastal junctions changed order")
                    p = self.line[np.arange(i, i + (j - i) % z + 1) % z]
                elif a.tobytes() in direction:
                    p = direction.pop(a.tobytes())
                else:
                    p = a.copy()
                    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
                    for k, u, v in [(0, l, t), (-1, r, t[-1] - t)]:
                        if u in where:
                            delta = self.line[where[u]] - a[k]
                            p += np.maximum(0.0, 1 - v / min(2.4, t[-1]))[:, None] ** 1.5 * delta
                            p[k] = self.line[where[u]]
                    direction[a[::-1].tobytes()] = p[::-1]
                ring.append(p[:-1])
            result.append(sh.Polygon(np.concatenate(ring)))
        result = np.array(result, object)
        audit(result, self.domain)
        return result

    def place(self, faces, xy, turn=0):
        """Re-index the shared boundary. Internal curves transform rigidly."""
        center = location(*xy, self.r)
        mat = rotation(turn)
        # Index a lattice side by its two integer endpoints. Compute each
        # undirected coordinate only once, independent of which neighbour uses it.
        out = []
        corners = [center + np.array([self.r, 0]) @ rotation(i) for i in range(6)]
        edges = []
        for i in range(6):
            if i >= 3:
                q = corners[(i + 1) % 6] + self.edge[::-1] @ rotation(i + 5)
            else:
                q = corners[i] + self.edge @ rotation(i + 2)
            edges.append(q[:-1])
        edge = np.concatenate(edges)
        for f in faces:
            x = coordinates(f)
            d, j = self.tree.query(x)
            coast = d < 1.0e-5
            v = (x - self.offset) @ mat + center
            v[coast] = edge[(j[coast] + self.n * turn) % len(edge)]
            out.append(sh.Polygon(v.round(6)))
        return np.asarray(out, object)


MOVES = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def axial(r):
    """List a solid hexagon by distance from the central tile."""
    cells = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if abs(i + j) <= r]
    return sorted(
        cells,
        key=lambda t: (
            max(abs(t[0]), abs(t[1]), abs(sum(t))),
            math.atan2(*location(*t, 1.0)[::-1]),
        ),
    )


def assemble(t, tiles, cells, turns, *, openwork=False):
    """Copy the cut faces by rigid motion only. All coincident edges must agree."""
    from .board import Board

    if len(set(cells)) != len(tiles) or len(turns) != len(tiles) or len(cells) != len(tiles):
        raise ValueError("Give every sector a different lattice position")
    xy = np.array([location(*c, t.r) for c in cells])
    faces = []
    names = []
    goals = []
    groups = []
    for i, (b, c, u) in enumerate(zip(tiles, cells, turns)):
        w = t.place(b.faces, c, u)
        faces.extend(w)
        names.extend(b.names)
        goals.extend(sh.transform(b.targets, lambda a: (a - t.offset) @ rotation(u) + xy[i]))
        groups.extend([i] * len(w))
    # Translate after rounding, keeping the lattice exactly common.
    faces = np.array(faces, object)
    offset = np.floor(sh.total_bounds(faces)[:2] * 1.0e6) * 1.0e-6
    faces = sh.transform(faces, lambda v: (v - offset).round(6))
    targets = sh.transform(np.asarray(goals), lambda v: v - offset)
    domain = sh.coverage_union_all(faces)
    if domain.geom_type != "Polygon" or (domain.interiors and not openwork):
        raise ValueError("Check connectivity and holes in the arrangement")
    result = Board(faces, targets, [], "".join(names), domain)
    result.audit()
    return result, np.array(groups), xy - offset
