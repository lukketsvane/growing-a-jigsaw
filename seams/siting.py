"""Learn which recesses are worth protecting before contact relaxation.

Features are available before the first packing step. They use the outline
and a proposed pose relative to the walls and the *unlabelled* other sites.
Coordinates are measured in units of nominal piece size. There are no shape
IDs, absolute angles, final scales or outcomes in the feature vector.
"""

from pathlib import Path

import numpy as np
import shapely as sh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def neighbourhood(sites):
    n = len(sites)
    if n < 2:
        raise ValueError("Placement needs at least two sites")
    return cKDTree(sites).query(sites, k=min(n, 9))[1][:, 1:]


def proposal(shape, bounds, sites, near, subset, angles, pitch, rim=None):
    """Features [site, rotation, recess, channel] and an overlap prior.

    A single dummy recess carries the size and wall features for a convex
    shape. Its transfer loss is masked during training.
    """
    lo, hi = np.reshape(bounds, (2, 2))
    loc = sites[subset]
    margin = np.column_stack([loc - lo, hi - loc])
    nbr = sites[near[subset]] - loc[:, None, :]
    radii = np.linalg.norm(nbr, axis=-1)
    mat = np.array([np.cos(angles), np.sin(angles), -np.sin(angles), np.cos(angles)])
    mat = mat.T.reshape(-1, 2, 2)
    a = len(subset)
    b = len(angles)
    k = max(len(shape.slots), 1)
    feats = []

    def add(x):
        feats.append(np.broadcast_to(x, (a, b, k)))

    def scalar(x):
        add(np.array(x))

    def site(x):
        add(x[:, None, None])

    # Distances to the four walls at the four extremal support lines.
    extents = shape.centers @ mat
    spans = np.concatenate([-extents, extents], axis=2) + shape.radii[None, :, None]
    reach = spans.max(1)
    slack = margin[:, None, :] - 0.72 * reach
    gap = np.maximum(0.0, -0.015 - slack.min(2))
    largest = np.min(margin[:, None, :] / np.maximum(0.05, reach), axis=2)
    neighbourhood_size = radii.min(1)
    scalar(1.625 / (pitch * 0.1))
    scalar(len(shape.slots) / 5.0)
    scalar(shape.height)
    scalar(shape.polygon.length / 8.0)
    scalar(shape.radii.max())
    site(neighbourhood_size)
    site(np.minimum(radii, 2.0).mean(1))
    if rim is not None:
        # The nearest wall need not touch an extremal support line of
        # the bounding box. Probe every disk at the same nominal scale.
        margin = rim.distances(loc)
        poses = loc[:, None, None, :] + 0.72 * extents[None]
        clearance = rim.distances(poses) - 0.72 * shape.radii[None, None, :, None]
        slack = clearance.min(2)
        gap = np.maximum(0.0, -0.015 - slack[..., 0])
        reach = np.linalg.norm(shape.centers, axis=1) + shape.radii
        largest = 0.72 + (clearance[..., 0] / np.maximum(0.05, reach)).min(-1)
    for z in np.sort(margin, axis=1).T[:2]:
        site(np.minimum(z, 1.8))
    add(largest[:, :, None].clip(0, 1.4))
    for t in (0, 1):
        add(np.sort(slack, axis=2)[:, :, t, None].clip(-1.0, 1.0))
    # Keep the factor for clipping slots when the nominal scale cannot fit.
    if shape.slots:
        paths, r = zip(*shape.slots)
        u, v = np.stack(paths).transpose(1, 0, 2)
        r = np.array(r)
    else:
        u, v, r = np.zeros((1, 2)), np.array([[0.01, 0.0]]), np.zeros(1)
    v0 = v - u
    length = np.linalg.norm(v0, axis=1)
    unit = v0 / length[:, None]
    add(r)
    add(length)
    add(r * pitch)
    add((v * unit).sum(1))
    add(np.linalg.norm(u, axis=1))
    add(np.linalg.norm(v, axis=1))
    rot = unit @ mat
    mouth = v @ mat
    tip = u @ mat
    for q in (0.72 * tip, 0.72 * mouth, 0.72 * mouth + 0.21 * rot):
        where = loc[:, None, None, :] + q[None]
        if rim is None:
            wall = np.concatenate([where - lo, hi - where], axis=3)
            idx = wall.argmin(3)
            normal = np.concatenate([-rot, rot], axis=2)
            add(wall.min(3).clip(-1.0, 1.0))
            add(normal[np.arange(b)[None, :, None], np.arange(k)[None, None, :], idx])
            add(np.partition(wall, 1, axis=3)[..., 1].clip(-1.0, 1.0))
        else:
            wall, normals = rim.distances(where, gradient=True)
            normal = normals[..., 0, :]
            unit_normal = normal / np.maximum(
                np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8
            )
            add(wall[..., 0].clip(-1.0, 1.0))
            add(-(unit_normal * rot[None]).sum(-1))
            add(wall[..., 1].clip(-1.0, 1.0))
        # The nearest other seed and the best nearly collinear seed.
        dv = nbr[:, None, None, :, :] - q[None, :, :, None, :]
        norm = np.linalg.norm(dv, axis=4)
        along = (dv * rot[None, :, :, None, :]).sum(4)
        direction = along / np.maximum(norm, 1.0e-6)
        add(np.minimum(norm.min(3), 1.6))
        add(np.take_along_axis(direction, norm.argmin(3)[..., None], axis=3)[..., 0])
        add((norm - 0.45 * direction).min(3))
    return np.stack(feats, axis=-1).astype(np.float32), (gap / 0.16) ** 2


class Value:
    """A shared MLP followed by optimal assignment of the proposed jobs."""

    def __init__(
        self,
        path,
        penalty=0.20,
        quality=0.50,
        normalise=0.0,
        turns=32,
        spread=0.0,
        maxjobs=18,
    ):
        with np.load(Path(path), allow_pickle=False) as z:
            self.mean = z["mean"]
            self.std = z["std"]
            self.layers = [(z[f"w{k}"].T, z[f"b{k}"]) for k in range(int(z["layers"]))]
        self.penalty = penalty
        self.quality = quality
        self.normalise = normalise
        self.turns = turns
        self.spread = spread
        self.maxjobs = maxjobs

    def predict(self, x):
        p = ((x - self.mean) / self.std).clip(-5.0, 5.0)
        for k, (w, b) in enumerate(self.layers):
            p = p @ w + b
            if k + 1 < len(self.layers):
                p = p / (1.0 + np.exp(-np.clip(p, -40.0, 40.0)))
        return 1.0 / (1.0 + np.exp(-np.clip(p, -40.0, 40.0)))

    def __call__(self, jobs, region, centres, angles, upright, pitch):
        n = len(jobs)
        if n < 2:
            return jobs, angles
        rim = None
        if not region.equals(sh.box(*region.bounds)):
            from .pack import _Boundary
            from .rim import Rim

            rim = Rim(_Boundary(region, n))
        near = neighbourhood(centres)
        bins = 1 if upright else self.turns
        # The same grid of rotations suffices for identical input outlines.
        unit = 0.0 if upright else angles[0]
        turn = unit + np.arange(bins) * 2 * np.pi / bins
        costs = np.full((n, n), np.inf)
        chosen = np.zeros((n, n))
        # Limit the size of the per-candidate tensor for large sheets.
        # Identical shapes share one pass and one row of costs.
        for first, shape in enumerate(jobs):
            if np.isfinite(costs[first]).any():
                continue
            same = np.array([i for i, s in enumerate(jobs) if s is shape])
            for start in range(0, n, self.maxjobs):
                ss = np.arange(start, min(start + self.maxjobs, n))
                x, h = proposal(
                    shape, region.bounds, centres, near, ss, turn, pitch, rim=rim
                )
                y = self.predict(x)
                count = len(shape.slots)
                shortfall = (1.0 - y[:, :, :count, 0]).sum(2) / max(
                    1, count
                ) ** self.normalise
                fidelity = y[..., 2].mean(2)
                score = shortfall + self.penalty * h - self.quality * fidelity
                if self.spread:
                    score += self.spread * (1.0 - y[..., 1].mean(2))
                k = score.argmin(1)
                costs[np.ix_(same, ss)] = score[np.arange(len(ss)), k]
                chosen[np.ix_(same, ss)] = turn[k]
        other, site = linear_sum_assignment(costs - 1.0e-8 * np.eye(n))
        order = other[np.argsort(site)]
        return [jobs[i] for i in order], chosen[order, np.arange(n)]
