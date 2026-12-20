"""Place a mixture of silhouettes by optimizing contacts between inscribed disks."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import shapely as sh
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .shapes import posed


@dataclass
class Layout:
    targets: np.ndarray
    openings: list
    names: str
    domain: object
    centers: np.ndarray
    area: float
    coverage: float
    types: tuple = ()
    poses: np.ndarray | None = None


def _sites(domain, n, rng):
    """Sampled centroidal relaxation gives positions, not final seams."""
    lo, hi = np.array(domain.bounds).reshape(2, 2)
    sample = rng.uniform(
        lo, hi, size=(int(max(4096, 112 * n) * np.prod(hi - lo) / domain.area), 2)
    )
    sample = sample[sh.contains_xy(domain, *sample.T)]
    if len(sample) < n:
        raise ValueError("Insufficient room for the requested seed count")
    z = sample[rng.choice(len(sample), n, replace=False)]
    for _ in range(13):
        who = cKDTree(z).query(sample)[1]
        z = np.column_stack([np.bincount(who, p, minlength=n) for p in sample.T])
        z /= np.bincount(who, minlength=n)[:, None].clip(1)
    return z


class _Boundary:
    def __init__(self, domain, n):
        self.lo, self.hi = np.array(domain.bounds).reshape(2, 2)
        self.rect = domain.equals(sh.box(*domain.bounds))
        if not self.rect:
            self.outline = domain
            self.scale = min(90.0, 1750.0 / max(self.hi - self.lo))
            self.offset = self.lo - 2.0
            size = tuple(
                np.ceil((self.hi - self.lo + 4.0)[::-1] * self.scale).astype(int)
            )
            src = np.zeros(size, np.uint8)
            for curve in [domain.exterior, *domain.interiors]:
                p = (sh.get_coordinates(curve) - self.offset) * self.scale
                cv2.fillPoly(
                    src, [np.rint(p).astype(np.int32)], int(curve == domain.exterior)
                )
            self.field = (
                cv2.distanceTransform(src, cv2.DIST_L2, 5)
                - cv2.distanceTransform(1 - src, cv2.DIST_L2, 5)
            ) / self.scale

    def residual(self, p, r):
        if self.rect:
            d = np.minimum(p - r[:, None] - self.lo, 0.0) + np.maximum(
                p + r[:, None] - self.hi, 0.0
            )
            return 0.5 * np.sum(d * d), d, np.abs(d).sum(1)
        u = np.clip(
            (p - self.offset) * self.scale,
            0.0,
            np.array(self.field.shape)[::-1] - 1.001,
        )
        a = u.astype(int)
        x, y = a.T
        s, t = (u - a).T
        f = self.field
        b, c, d, e = f[y, x], f[y, x + 1], f[y + 1, x], f[y + 1, x + 1]
        distance = (1 - t) * ((1 - s) * b + s * c) + t * ((1 - s) * d + s * e)
        g = (
            np.column_stack(
                ((1 - t) * (c - b) + t * (e - d), (1 - s) * (d - b) + s * (e - c))
            )
            * self.scale
        )
        gap = np.maximum(0.0, r - distance)
        return 0.5 * np.sum(gap**2), -gap[:, None] * g, gap


def _jobs(shapes, n, rng):
    if n < len(shapes):
        raise ValueError("Request at least one piece per input silhouette")
    ids = np.arange(n) % len(shapes)
    return [shapes[i] for i in rng.permutation(ids)]


def pack(
    shapes,
    domain,
    count,
    seed,
    upright=False,
    steps=210,
    placement=None,
    initial=None,
    refine=None,
):
    if count < 1 or not shapes or not domain.is_valid or domain.geom_type != "Polygon":
        raise ValueError("Provide at least one piece and a connected board")
    rng = np.random.default_rng(seed)
    length = math.sqrt(domain.area / count)
    region = sh.transform(domain, lambda a: a / length)
    wall = _Boundary(region, count)
    jobs = _jobs(shapes, count, rng)
    centers = _sites(region, count, rng)
    angles = np.zeros(count) if upright else rng.uniform(-np.pi, np.pi, count)
    if initial is not None:
        expected = sorted(map(id, jobs))
        jobs, angles = initial(jobs, region, centers, angles, upright, length)
        if sorted(map(id, jobs)) != expected or np.shape(angles) != (count,):
            raise ValueError(
                "A pose proposal must return the same shapes and one angle per site"
            )
        if not np.isfinite(angles).all() or (upright and np.any(angles)):
            raise ValueError("Invalid rotation in a pose proposal")
    pts = np.concatenate([s.centers for s in jobs])
    radii = np.concatenate([s.radii for s in jobs])
    ids = np.repeat(np.arange(count), [len(s.radii) for s in jobs])
    z = np.column_stack((centers, angles, np.full(count, 0.47)))
    ref = z.copy()
    contacts = None
    if placement is not None:
        from .contacts import Contacts

        contacts = Contacts(jobs, wall, placement)

    def loss(params, pressure):
        x = params.reshape(count, 4)
        scale = x[:, 3]
        c = np.cos(x[:, 2])[ids]
        s = np.sin(x[:, 2])[ids]
        local = np.column_stack(
            (c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1])
        )
        delta = scale[ids, None] * local
        p = x[ids, :2] + delta
        r = scale[ids] * radii
        # A quarter of a millimetre of spacing at a 30 mm pitch.
        padding = 0.008
        bound, dp, dr = wall.residual(p, r + padding)
        pairs = cKDTree(p).query_pairs(2 * r.max() + padding, output_type="ndarray")
        i, j = pairs[ids[pairs[:, 0]] != ids[pairs[:, 1]]].T
        diff = p[i] - p[j]
        dist = np.sqrt(np.einsum("ij,ij->i", diff, diff) + 1e-14)
        gap = r[i] + r[j] + padding - dist
        active = gap > 0.0
        i, j, gap, dist, diff = (u[active] for u in (i, j, gap, dist, diff))
        weight = pressure
        force = -diff * (gap / dist)[:, None]
        for k in range(2):
            dp[:, k] += np.bincount(i, force[:, k], len(r)) - np.bincount(
                j, force[:, k], len(r)
            )
        dr += np.bincount(i, gap, len(r)) + np.bincount(j, gap, len(r))
        if contacts is not None or learned is not None:
            # Keep attraction independent of the contact penalty schedule.
            dp *= weight
            dr *= weight
            added, extra = 0.0, np.zeros_like(x)
            for penalty in (contacts, learned):
                if penalty is not None:
                    energy, force = penalty(x, p, r, ids, dp, dr)
                    added += energy
                    extra += force
        dd = np.column_stack(
            (
                dp,
                delta[:, 0] * dp[:, 1] - delta[:, 1] * dp[:, 0],
                (dp * local).sum(1) + dr * radii,
            )
        )
        grad = np.column_stack([np.bincount(ids, a, count) for a in dd.T])
        value = weight * (0.5 * gap @ gap + bound)
        if contacts is not None or learned is not None:
            grad += extra
            value += added
        else:
            grad *= weight
        target = 1.01
        value += 0.5 * np.sum((scale - target) ** 2) + 0.42 * np.sum(
            (scale - scale.mean()) ** 2
        )
        grad[:, 3] += scale - target + 0.84 * (scale - scale.mean())
        # Weak positional spring discourages exchanging distant pieces.
        shift = x[:, :2] - ref[:, :2]
        value += 0.001 * np.sum(shift**2)
        grad[:, :2] += 0.002 * shift
        return float(value), grad.ravel()

    bounds = [
        (None, None),
        (None, None),
        (0.0, 0.0) if upright else (None, None),
        (0.52, 1.19),
    ] * count
    learned = None
    for weight, frac in [(6.0, 0.35), (24.0, 0.40), (150.0, 0.25)]:
        result = minimize(
            loss,
            z.ravel(),
            args=(weight,),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options=dict(
                maxiter=max(5, int(steps * frac)), ftol=1e-9, maxcor=7, maxls=30
            ),
        )
        z = result.x.reshape(count, 4)
    # A model trained on placed shapes should first see a relaxed layout.
    if refine is not None:
        learned = refine.bind(jobs, wall, length)
        if learned is not None:
            result = minimize(
                loss,
                z.ravel(),
                args=(150.0,),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options=dict(maxiter=refine.steps, ftol=1e-9, maxcor=7, maxls=30),
            )
            z = result.x.reshape(count, 4)
    if not np.isfinite(z).all():
        raise ValueError("Packing failed")
    targets, slots = [], []
    for i, shape in enumerate(jobs):
        p, openings = posed(shape, i, z[i, :2] * length, z[i, 3] * length, z[i, 2])
        targets.append(p)
        slots.extend(openings)
    coverage = sh.intersection(sh.union_all(targets), domain).area / domain.area
    type_index = {id(q): k for k, q in enumerate(shapes)}
    chars = "".join(s.name[:1] or "?" for s in jobs)
    return Layout(
        np.asarray(targets, object),
        slots,
        chars,
        domain,
        z[:, :2] * length,
        domain.area,
        coverage,
        tuple(type_index[id(t)] for t in jobs),
        z.copy(),
    )
