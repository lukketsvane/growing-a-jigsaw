"""Optional pose constraints for the negative space between fingers of an outline."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Placement:
    rim: float = 0.0  # weight for protecting a corridor near the edge
    pull: float = 0.0  # weight for drawing a nearby disk into a pocket
    room: float = 0.22  # nominal clearance around a mouth in pitch units
    conflict: float = 0.0  # discourage incompatible requests at one spot


class Contacts:
    """A virtual probe exerts forces on the rigid shapes that own it."""

    def __init__(self, jobs, wall, setting):
        self.wall = wall
        self.setting = setting
        self.ids = np.repeat(np.arange(len(jobs)), [len(s.slots) for s in jobs])
        self.n = len(jobs)
        if self.ids.size:
            paths = np.stack([path for s in jobs for path, _ in s.slots])
            a, b = paths[:, 0], paths[:, 1]
            self.mouth = b
            self.mid = 0.46 * a + 0.54 * b
            self.k = max(len(s.centers) for s in jobs) + 9

    def __call__(self, pose, disks, radii, owners, dp, dr):
        """Return energy and pose gradient, add forces on donor disks in place."""
        cfg = self.setting
        g = np.zeros_like(pose)
        who = self.ids
        if not len(who) or self.n == 1:
            return 0.0, g
        origin = pose[who, :2]
        theta = pose[who, 2]
        c = np.cos(theta)
        s = np.sin(theta)
        scale = pose[who, 3:4]

        def at(points):
            rot = np.column_stack(
                (c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1])
            )
            return origin + scale * rot, rot

        def apply(rot, force):
            twist = (rot[:, 0] * force[:, 1] - rot[:, 1] * force[:, 0]) * scale.ravel()
            values = np.column_stack((force, twist, (rot * force).sum(1)))
            for k, v in enumerate(values.T):
                g[:, k] += np.bincount(who, v, self.n)

        cost = 0.0
        if cfg.rim:
            q, rot = at(self.mouth)
            loss, force, _ = self.wall.residual(q, np.full(len(q), cfg.room))
            cost += cfg.rim * loss
            apply(rot, cfg.rim * force)
        if cfg.pull or cfg.conflict:
            q, rot = at(self.mid)
            force = np.zeros_like(q)
            if cfg.pull:
                # The closest disk from a different owner attracts the axis.
                # A shortlist keeps large layouts sparse, even for one shape
                # copied several hundred times.
                d, pairs = cKDTree(disks).query(q, k=min(self.k, len(disks)))
                slack = d - radii[pairs]
                slack[owners[pairs] == who[:, None]] = np.inf
                pick = np.arange(len(who)), np.argmin(slack, axis=1)
                j = pairs[pick]
                gap = np.maximum(0.0, slack[pick])
                cost += 0.5 * cfg.pull * (gap @ gap)
                u = cfg.pull * (gap / np.maximum(d[pick], 1e-8))[:, None] * (q - disks[j])
                force += u
                for k, v in enumerate(u.T):
                    dp[:, k] -= np.bincount(j, v, len(disks))
                dr -= np.bincount(j, cfg.pull * gap, len(disks))
            if cfg.conflict:
                edges = cKDTree(q).query_pairs(0.18, output_type="ndarray")
                i, j = edges[who[edges[:, 0]] != who[edges[:, 1]]].T
                diff = q[i] - q[j]
                dist = np.sqrt((diff * diff).sum(1) + 1.0e-14)
                gap = 0.18 - dist
                cost += 0.5 * cfg.conflict * (gap @ gap)
                v = -cfg.conflict * (gap / dist)[:, None] * diff
                for k, u in enumerate(v.T):
                    force[:, k] += np.bincount(i, u, len(q)) - np.bincount(j, u, len(q))
            apply(rot, force)
        return cost, g


@dataclass(frozen=True)
class RefineContacts:
    """Apply a geometric energy after the initial packing, for matched comparisons."""

    setting: Placement
    steps: int = 34

    def bind(self, jobs, wall, pitch):
        return Contacts(jobs, wall, self.setting)
