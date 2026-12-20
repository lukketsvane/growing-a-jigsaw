"""An outcome model as a continuous energy on whole-board placements.

The inputs probe walls, neighbouring material and openings that would
compete for the same space. The derivative moves both sides of every
contact. It uses no differentiation through rasterisation or contour fits.
"""

import numpy as np
from scipy.spatial import cKDTree

from .siting import Value


def distance(probe, who, point, owner, radius, limit=0.46, order=7):
    """Smooth distance to other material with a compactly supported kernel.

    For slack s = norm(x-y)-r, return L-||relu(L-s)||_p per probe.
    A disk exactly at the cutoff contributes zero. If it is the only
    contact the derivative has a kink, where we choose zero force.
    """
    size = len(probe)
    near = cKDTree(probe).sparse_distance_matrix(
        cKDTree(point), limit + max(0.0, float(radius.max())), output_type="ndarray"
    )
    i, j, d = near["i"], near["j"], near["v"]
    keep = (who[i] != owner[j]) & (d < limit + radius[j])
    i, j, d = i[keep], j[keep], d[keep]
    h = limit - d + radius[j]
    norm = np.bincount(i, h**order, size) ** (1.0 / order)

    def back(grad, dp, dr):
        w = grad[i] * (h / np.maximum(norm[i], 1.0e-12)) ** (order - 1)
        force = (probe[i] - point[j]) * (w / np.maximum(d, 1.0e-10))[:, None]
        dq = np.zeros_like(probe)
        for t in (0, 1):
            dq[:, t] = np.bincount(i, force[:, t], size)
            dp[:, t] -= np.bincount(j, force[:, t], len(point))
        dr -= np.bincount(j, w, len(point))
        return dq

    return limit - norm, back


def rotate(x, centre, theta, scale):
    u, v = x[..., 0], x[..., 1]
    c, s = np.cos(theta), np.sin(theta)
    y = np.stack([c * u - s * v, s * u + c * v], -1)
    return centre + scale[..., None] * y, y


def forces(ids, rot, scale, val, n):
    """Chain rule for a scaled rotation followed by a translation."""
    torque = scale * (rot[:, 0] * val[:, 1] - rot[:, 1] * val[:, 0])
    push = np.column_stack((val, torque, (rot * val).sum(1)))
    return np.column_stack([np.bincount(ids, v, n) for v in push.T])


class Probes:
    def __init__(self, jobs, bounds, pitch, rim=None):
        self.rim = rim
        self.lo, self.hi = np.reshape(bounds, (2, 2))
        self.n = len(jobs)
        self.pitch = pitch
        self.slot = np.repeat(np.arange(len(jobs)), [len(t.slots) for t in jobs])
        self.ids = np.repeat(np.arange(len(jobs)), [len(t.radii) for t in jobs])
        self.local = np.concatenate([t.centers for t in jobs])
        self.radii = np.concatenate([t.radii for t in jobs])
        if not len(self.slot):
            return
        points, radius = zip(*(z for t in jobs for z in t.slots))
        u, v = np.stack(points).transpose(1, 0, 2)
        r = self.rad = np.array(radius)
        e = self.length = np.linalg.norm(v - u, axis=-1)
        a = (v - u) / e[:, None]
        b = a[:, ::-1] * [1.0, -1.0]
        off = b * (r + 0.10)[:, None]
        mid = 0.48 * u + 0.52 * v
        self.q = np.stack(
            [u, mid, v, v + 0.25 * a, v + 0.50 * a, mid + off, mid - off], 1
        )
        self.fixed = np.column_stack(
            (
                np.broadcast_to(16.25 / pitch, e.shape),
                np.array(
                    [
                        [
                            len(j.slots) / 5.0,
                            j.height,
                            j.polygon.length / 8.0,
                            j.radii.max(),
                        ]
                        for j in jobs
                    ]
                )[self.slot],
                r,
                e,
                (v * a).sum(1),
                np.linalg.norm(u, axis=1),
                np.linalg.norm(v, axis=1),
            )
        )

    def disks(self, pose):
        x = pose[self.ids]
        return rotate(self.local, x[:, :2], x[:, 2], x[:, 3])[0], x[:, 3] * self.radii

    def features(self, pose, disks=None, radii=None):
        """One vector per gap. Its pullback also updates disk derivatives."""
        if not len(self.slot):
            raise ValueError("No recesses on this sheet")
        if disks is None:
            disks, radii = self.disks(pose)
        who = self.slot
        p = pose[who]
        scale = p[:, 3]
        q, rot = rotate(self.q, p[:, None, :2], p[:, 2:3], p[:, 3:4])
        m = q.shape[1]
        q = q.reshape(-1, 2)
        ow = np.repeat(who, m)
        if self.rim is None:
            wall = np.concatenate([q - self.lo, self.hi - q], 1)
            sides = np.argsort(wall, axis=1)[:, :2]
            slack = np.take_along_axis(wall, sides, 1)
            axis = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
            normals = axis[sides]
        else:
            slack, normals = self.rim.distances(q, gradient=True)
        wall_active = slack < 1.10
        rim = np.minimum(slack, 1.10)
        # Another owner's marked window may ask for the opposite transfer.
        mid = q[1::m]
        pocket_radius = self.rad * scale
        near, material = distance(q, ow, disks, self.ids, radii)
        conflict, apart = distance(q, ow, mid, who, pocket_radius, 0.40)
        base = np.stack(
            [scale, self.rad * scale * self.pitch / 4.0, self.length * scale], -1
        )
        values = np.concatenate((rim, near[:, None], conflict[:, None]), axis=1)
        x = np.column_stack((self.fixed, base, values.reshape(len(who), -1)))

        def backward(g, dp, dr):
            k = self.fixed.shape[1]
            ds = (
                g[:, k]
                + g[:, k + 1] * self.rad * self.pitch / 4.0
                + g[:, k + 2] * self.length
            )
            # Wall normals point towards increasing clearance.
            h = g[:, k + 3 :].reshape(-1, 4)
            gradient = (normals * (wall_active * h[:, :2])[..., None]).sum(1)
            gradient += material(h[:, 2], dp, dr)
            offset = np.zeros_like(mid)
            stretch = np.zeros_like(pocket_radius)
            gradient += apart(h[:, 3], offset, stretch)
            gradient[1::m] += offset
            ds += stretch * self.rad
            out = forces(ow, rot.reshape(-1, 2), pose[ow, 3], gradient, self.n)
            out[:, 3] += np.bincount(who, ds, self.n)
            return out

        return x, backward


class Potential(Value):
    """Prediction of measured outcomes, plus its analytic input derivative."""

    def __init__(self, path, weight=0.012, quality=0.50, keep=0.25, log=0.0, steps=34):
        super().__init__(path, quality=quality)
        if self.mean.shape not in ((41,), (69,)) or self.layers[-1][1].shape != (4,):
            raise ValueError("Use a continuous placement model for this step")
        self.weight = weight
        self.keep = keep
        self.log = log
        self.steps = steps

    def evaluate(self, x):
        raw = (x - self.mean) / self.std
        h = raw.clip(-5.0, 5.0)
        slopes = []
        for j, (w, b) in enumerate(self.layers):
            h = h @ w + b
            sig = 1.0 / (1.0 + np.exp(-h.clip(-40.0, 40.0)))
            if j + 1 == len(self.layers):
                break
            slopes.append(sig * (1.0 + h * (1.0 - sig)))
            h = h * sig
        # The logarithmic term keeps pressure on low-probability successes.
        weight = np.array([1.0, self.keep, self.quality, 0.0])
        scalar = ((1.0 - sig) @ weight).sum()
        delta = -sig * (1.0 - sig) * weight
        if self.log:
            scalar += self.log * np.logaddexp(-h[:, 0], 0.0).sum()
            delta[:, 0] += self.log * (sig[:, 0] - 1.0)
        delta = delta @ self.layers[-1][0].T
        for slope, (w, b) in zip(slopes[::-1], self.layers[-2::-1]):
            delta = (delta * slope) @ w.T
        return scalar, delta * ((np.abs(raw) < 5.0) / self.std)

    def bind(self, jobs, wall, pitch):
        rim = None
        if not wall.rect:
            from .rim import Rim

            rim = Rim(wall)
        if self.mean.shape == (69,):
            from .accord import Coupled

            signals = Coupled(jobs, [wall.lo, wall.hi], pitch, rim=rim)
        else:
            signals = Probes(jobs, [wall.lo, wall.hi], pitch, rim=rim)
        if len(signals.slot) == 0:
            return None

        def energy(pose, disks, radii, ids, dp, dr):
            x, pullback = signals.features(pose, disks, radii)
            e, g = self.evaluate(x)
            return e * self.weight, pullback(g * self.weight, dp, dr)

        return energy
