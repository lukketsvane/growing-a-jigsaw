"""Two local wall distances for placement on a curved sheet.

One side of a corner can turn a recess towards the other side. The
ordinary signed distance only describes the nearer side. To represent
the other we first group boundary segments by inward normal, then
find the smallest radius that reaches two different directions.
"""

import cv2
import numpy as np
import shapely as sh
from shapely.geometry.polygon import orient


def second_wall(maps):
    """Minimax radius over pairs at least two octants apart."""
    cloud = np.full(maps[0].shape, np.inf, np.float32)
    for i, u in enumerate(maps):
        # A radius reaches a pair when it exceeds both distances.
        for j in range(i + 2, min(len(maps), i + 7)):
            np.minimum(cloud, np.maximum(u, maps[j]), out=cloud)
    return cloud


def interpolate(field, points, offset, scale, gradient=False):
    """Bilinear samples and, optionally, the derivative of these very samples."""
    shape = points.shape
    p = points.reshape(-1, 2)
    raw = (p - offset) * scale
    upper = np.array(field.shape)[::-1] - 1.001
    u = raw.clip(0.0, upper)
    ij = u.astype(int)
    a, b = ij.T
    s, t = (u - ij).T
    f, g = field[b, a], field[b, a + 1]
    h, k = field[b + 1, a], field[b + 1, a + 1]
    val = ((1 - t) * ((1 - s) * f + s * g) + t * ((1 - s) * h + s * k)).reshape(
        shape[:-1]
    )
    if not gradient:
        return val
    dx = (1 - t) * (g - f) + t * (k - h)
    dy = (1 - s) * (h - f) + s * (k - g)
    grad = np.column_stack((dx, dy)) * scale * ((raw >= 0.0) & (raw <= upper))
    return val, grad.reshape(shape)


class Rim:
    """Map a local tangent and a second direction to the existing wall channels."""

    def __init__(self, wall):
        if wall.rect:
            raise ValueError("Use exact rectangular distances on a rectangle")
        self.wall = wall
        self.primary = wall.field
        # A coarser field suffices for the secondary feature. Limit peak
        # memory independently of the size and perimeter of the puzzle.
        self.scale = min(wall.scale, 760.0 / max(self.primary.shape) * wall.scale)
        dims = tuple(
            np.ceil(np.array(self.primary.shape) * self.scale / wall.scale).astype(int)
        )
        bins = [[] for _ in range(8)]
        oriented = orient(wall.outline)
        for line in (oriented.exterior, *oriented.interiors):
            v = sh.get_coordinates(line)
            d = np.diff(v, axis=0)
            octant = (
                np.floor(np.arctan2(d[:, 1], d[:, 0]) * (4 / np.pi) + 2.5).astype(int)
                % 8
            )
            px = np.rint((v - wall.offset) * self.scale).astype(np.int32)
            for i, k in enumerate(octant):
                if d[i].any():
                    bins[k].append(px[i : i + 2])
        maps = []
        for lines in bins:
            if lines:
                mask = np.ones(dims, np.uint8)
                cv2.polylines(mask, lines, False, 0, 1)
                maps.append(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / self.scale)
            else:
                maps.append(np.full(dims, 1e4, np.float32))
        self.other = second_wall(maps)

    def signed(self, p, gradient=False):
        w = self.wall
        return interpolate(self.primary, p, w.offset, w.scale, gradient)

    def distances(self, p, gradient=False):
        a = self.signed(p, gradient)
        b = interpolate(self.other, p, self.wall.offset, self.scale, gradient)
        if not gradient:
            return np.stack((a, np.maximum(b, a)), -1)
        (a, da), (b, db) = a, b
        db = np.where((a > b)[..., None], da, db)
        return np.stack((a, np.maximum(b, a)), -1), np.stack((da, db), -2)
