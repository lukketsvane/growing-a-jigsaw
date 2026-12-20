"""Keep track of whether two probes approach the same foreign shape.

Rows of the donor-by-probe response matrix are anonymous. Its column
Gram matrix changes if two nearby clusters of disks exchange identity,
even if the union of all their disks stays exactly fixed.
"""

import numpy as np
from scipy.spatial import cKDTree

from .potential import Probes, forces, rotate


def coherence(q, who, point, ids, radius, *, limit=0.55, power=5, smooth=0.045):
    """Return one triangular matrix per opening and a sparse pullback.

    q has one row per window and one column per probe. Lexicographic
    packing stores a donor row only if at least one of its disks is near.
    """
    g, h, t = q.shape
    x = q.reshape(g * h, 2)
    if t != 2 or len(who) != g or power < 2 or smooth <= 0:
        raise ValueError("Invalid probe matrix or smoothing parameters")
    n = int(max(ids.max(initial=0), who.max(initial=0))) + 1
    near = cKDTree(x).sparse_distance_matrix(
        cKDTree(point), limit + max(0.0, float(radius.max(initial=0))), output_type="ndarray"
    )
    i, j, d = near["i"], near["j"], near["v"]
    use = (who[i // h] != ids[j]) & (d < limit + radius[j])
    i, j, d = i[use], j[use], d[use]
    gap = limit + radius[j] - d
    key, member = np.unique(i // h * n + ids[j], return_inverse=True)
    label = key // n
    pair = member * h + i % h
    a = np.bincount(pair, gap**power, len(key) * h).reshape(-1, h)
    p, r = np.triu_indices(h)
    bins = label[:, None] * len(p) + np.arange(len(p))
    b = np.bincount(bins.ravel(), (a[:, p] * a[:, r]).ravel(), g * len(p)).reshape(g, len(p))
    y = (smooth ** (2 * power) + b) ** (1.0 / (2 * power))

    def back(grad, dp, dr):
        # The two entries at an off-diagonal position each receive one
        # term. For a diagonal entry both terms flow to the same probe.
        u = (grad * (y ** (1 - 2 * power) / (2 * power)))[label]
        mat = np.zeros((len(label), h, h))
        mat[:, p, r] = u
        mat[:, r, p] += u
        da = np.einsum("ijk,ik->ij", mat, a)
        w = power * (gap ** (power - 1)) * da.ravel()[pair]
        force = (point[j] - x[i]) * (w / np.maximum(d, 1e-10))[:, None]
        dq = np.zeros_like(x)
        for k in (0, 1):
            dq[:, k] = np.bincount(i, force[:, k], len(x))
            dp[:, k] -= np.bincount(j, force[:, k], len(point))
        dr += np.bincount(j, w, len(point))
        return dq

    return y - smooth, back


class Coupled(Probes):
    """The original 41 features, augmented by the 28 joint responses."""

    def features(self, pose, disks=None, radii=None):
        if disks is None:
            disks, radii = self.disks(pose)
        a, base = super().features(pose, disks, radii)
        v = pose[self.slot]
        q, rot = rotate(self.q, v[:, None, :2], v[:, 2:3], v[:, 3:4])
        z, deriv = coherence(q, self.slot, disks, self.ids, radii)
        slots = np.repeat(self.slot, q.shape[1])

        def backward(g, dp, dr):
            dx = base(g[:, :41], dp, dr)
            dq = deriv(g[:, 41:], dp, dr)
            dx += forces(slots, rot.reshape(-1, 2), pose[slots, 3], dq, self.n)
            return dx

        return np.column_stack([a, z]), backward
