"""Rotation and assignment control for unpositioned drawings."""

import numpy as np
import shapely as sh
from scipy.optimize import linear_sum_assignment


def assign(
    shapes,
    domain,
    centres,
    angles,
    upright=False,
    cfg=(0.75, 0.28, True, 0.0),
    shared=False,
):
    scale, room, swap, cost = cfg
    n = len(centres)
    samples = 1 if upright else 32
    # Nearly identical costs retain the random site allotment.
    table = np.zeros((n, n))
    poses = np.zeros((n, n))
    wall = None
    if not domain.equals(sh.box(*domain.bounds)):
        from .pack import _Boundary
        from .rim import Rim

        wall = Rim(_Boundary(domain, n))
    lo, hi = np.reshape(domain.bounds, (2, 2))
    choices = np.arange(samples) * 2 * np.pi / samples
    for j, item in enumerate(shapes):
        theta = choices + angles[0 if shared else j]
        cs = np.cos(theta)
        sn = np.sin(theta)
        mat = np.stack([cs, sn, -sn, cs], 1).reshape(samples, 2, 2)

        def boundary(p, r):
            rotated = (p @ mat) * scale
            where = centres[:, None, None] + rotated[None]
            if wall is not None:
                return wall.signed(where) - np.asarray(r)
            return np.minimum(where - lo, hi - where).min(3) - np.asarray(r)

        # Compare penalties for a typical scale before local contact packing.
        d = boundary(item.centers, item.radii * scale)
        worst = np.maximum(0.0, -0.015 - d.min(2))
        prize = (worst / 0.16) ** 2
        if item.slots:
            points = np.array([p for p, r in item.slots])
            a, b = points[:, 0], points[:, 1]
            outward = b - a
            outward /= np.linalg.norm(outward, axis=1)[:, None]
            q = b + outward * (room * 0.65 / scale)
            near = boundary(q, 0.0)
            floor = boundary(0.5 * (a + b), 0.0)
            risk = (1.0 - np.clip((near + 0.06) / room, 0.0, 1.0)) ** 2
            edge = 1.0 - np.clip(floor / room, 0.0, 1.0)
            penalty = (risk + 0.5 * edge).sum(2)
            if cost:
                aim = centres[:, None, None] + (q @ mat)[None] * scale
                delta = aim[:, :, :, None, :] - centres[None, None, None, :, :]
                radius = np.sum(delta * delta, axis=-1) ** 0.5
                t = np.arange(n)
                radius[t, :, :, t] = 10.0
                penalty += cost * np.clip((radius.min(-1) - 0.37) / 0.48, 0.0, 2.0).sum(
                    2
                )
            prize += penalty
        k = prize.argmin(-1)
        table[j] = prize[np.arange(n), k]
        poses[j] = theta[k]
    if swap:
        axis = np.eye(n)
        row, col = linear_sum_assignment(table - 0.005 * axis)
        idx = row[np.argsort(col)]
    else:
        idx = np.arange(n)
    return [shapes[j] for j in idx], poses[idx, np.arange(n)]


def rule(name):
    """Fixed geometric controls. All use the same local contact optimizer."""
    settings = {
        "initial": (0.72, 0.24, False, 0.0),
        "matching": (0.72, 0.24, True, 0.0),
        "space": (0.71, 0.32, True, 0.0),
        "next": (0.72, 0.26, True, 0.25),
        "clear": (0.72, 0.28, True, 0.0),
        "shared": (0.72, 0.28, True, 0.0),
    }
    if name not in settings:
        raise ValueError("Unknown placement control")

    def begin(shapes, domain, centres, angles, upright, length):
        return assign(
            shapes,
            domain,
            centres,
            angles,
            upright,
            settings[name],
            shared=name == "shared",
        )

    return begin
