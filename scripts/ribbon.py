"""One fixed artwork per module. The two end points and their tangents stay put."""

import numpy as np
import shapely as sh
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from shapely import affinity

from seams.itinerary import point
from seams.modules import rotation


def arc(t, ports, flip=False):
    a, b = ports
    if (b - a) % 6 > 3 or (flip and (b - a) % 6 == 3):
        a, b = b, a
    theta = (b - a) % 6 * np.pi / 3
    scale = t.r / 54.0
    rad = 28.45 * scale
    rim = t.r * np.sqrt(3) / 2
    rho = 8.50 * scale
    h = np.arcsin(rho / (rad + rho))
    x0 = (rad + rho) * np.cos(h)
    bend = np.linspace(-np.pi / 2, -np.pi - h, 41)
    left = np.vstack([[rim, 0], [x0, rho] + rho * np.stack((np.cos(bend), np.sin(bend)), axis=1)])
    body = np.linspace(h, theta - h, 1 + round((theta - 2 * h) * rad / 0.32))
    right = left[::-1] * [1, -1] @ rotation(b - a)
    p = np.vstack(
        [left, rad * np.stack((np.cos(body[1:-1]), np.sin(body[1:-1])), axis=1), right]
    ) @ rotation(a + 0.5)
    p[0] = point(a, t.r)
    p[-1] = point(b, t.r)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=-1))]
    u = np.linspace(0, d[-1], 1 + round(d[-1] / 1.1))
    return np.stack([np.interp(u, d, v) for v in p.T], axis=1)


def thread(t, glyph, ports, flip=False):
    p = arc(t, ports, flip)
    coast = affinity.translate(t.domain, *-t.offset)
    figure = affinity.translate(glyph, *-t.offset)
    obstacle = coast.difference(figure)
    h = obstacle.boundary
    free = slice(5, len(p) - 5)

    # A sampled signed-distance penalty bends the cord around extended limbs.
    def energy(x):
        row = p.copy()
        row[free] = x.reshape(-1, 2)
        diff = row - p
        d2 = np.diff(row, n=2, axis=0)
        q = sh.points(row[free])
        spans = sh.get_coordinates(sh.shortest_line(q, h)).reshape(-1, 2, 2)
        disp = spans[:, 0] - spans[:, 1]
        radius = np.linalg.norm(disp, axis=-1).clip(1e-10)
        unit = disp / radius[:, None]
        sign = np.where(sh.contains(obstacle, q), 1.0, -1.0)
        delta = np.minimum(radius * sign - 3.20 * t.r / 54, 0.0)
        gradient = 0.12 * diff
        gradient[1:-1] -= 36 * d2
        gradient[:-2] += 18 * d2
        gradient[2:] += 18 * d2
        gradient[free] += 5 * (delta * sign)[:, None] * unit
        cost = 0.12 * (diff**2).sum() + 18 * (d2**2).sum() + 5 * delta @ delta
        return float(cost * 0.5), gradient[free].ravel()

    result = minimize(
        energy,
        p[free].ravel(),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=120, ftol=1.0e-10),
    )
    p[free] = result.x.reshape(-1, 2)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, d[-1], round(d[-1] / 0.18))
    line = CubicSpline(d, p, axis=0)(u)
    line[:10] = p[0] + u[:10, None] * (p[1] - p[0]) / d[1]
    line[-10:] = p[-1] + (d[-1] - u[-10:, None]) * (p[-2] - p[-1]) / (d[-1] - d[-2])
    curve = sh.LineString(line)
    if not curve.is_simple:
        raise ValueError("Check the bend")
    clear = min(figure.distance(curve), coast.boundary.distance(sh.LineString(line[24:-24])))
    if curve.difference(coast).length > 1e-5:
        raise ValueError(f"Outside the coast by {curve.difference(coast).length:.2f} mm")
    return line, float(clear)
