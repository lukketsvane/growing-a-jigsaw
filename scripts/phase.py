"""An independent implementation of Louis-Rosenberg, Resnick & Rosenkrantz (2012).

See PHASE.md for the source, equation numbers, unspecified constants, and
the explicit distinction between the printed coupling and our variant.
Use one independent temperature and phase per piece. Arrays have shape
[boards, pieces, height, width]. Spacing is one pixel.
"""
from dataclasses import dataclass, replace
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from seams.competition import project
from seams.field import Atlas


@dataclass(frozen=True)
class Physics:
    activate: float = .46
    inhibit: float = .08
    fill: float = .22
    noise: float = 1.
    start: str = "front"
    dt: float = .16
    thickness: float = .67
    tau: float = .47
    sensitivity: float = 8.
    alpha: float = .90
    temperature: float = .65
    coupling: str = "printed"
    steps: int = 100


BASE = Physics()
COOLED = replace(BASE, coupling="difference")
STYLES = {
    "front": replace(BASE, noise=0, steps=0),
    "disturbed": replace(BASE, steps=0),
    "paper": BASE,
    "paper-calm": replace(BASE, noise=.35, steps=48),
    "paper-long": replace(BASE, steps=300),
    "paper-thin": replace(BASE, thickness=.50, tau=.30, noise=.55),
    "paper-seed": replace(BASE, start="pinned", noise=.35, steps=48),
    "paper-dist": replace(BASE, start="distance", noise=.45, steps=48),
    "paper-sdf": replace(BASE, start="distance", noise=.0, steps=22),
    "paper-route": replace(BASE, start="route", noise=.35, steps=48),
    "paper-guide": replace(BASE, start="route", noise=.1, steps=12),
    "cold-dist": replace(COOLED, start="distance", noise=.4, steps=48),
    "cold-seed": replace(COOLED, start="pinned", noise=.35, steps=48),
    "cold": COOLED,
    "cold-fast": replace(COOLED, thickness=.53, tau=.24, sensitivity=14., steps=140),
    "cold-long": replace(COOLED, steps=300),
    "cold-calm": replace(COOLED, noise=.35, temperature=.4, steps=60),
}


def laplace(x, valid=None):
    """Five-point stencil. No flux across a boundary or into a fixed figure."""
    if valid is None:
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return (p[..., 2:, 1:-1] + p[..., :-2, 1:-1] +
                p[..., 1:-1, 2:] + p[..., 1:-1, :-2] - 4*x)
    y = (x[..., 1:, :] - x[..., :-1, :]) * (valid[..., 1:, :] & valid[..., :-1, :])
    z = (x[..., 1:] - x[..., :-1]) * (valid[..., 1:] & valid[..., :-1])
    return (F.pad(y, (0, 0, 0, 1))-F.pad(y, (0, 0, 1, 0)) +
            F.pad(z, (0, 1))-F.pad(z, (1, 0)))


def phase_force(p, m, coupling):
    """O(n) reduction of the full off-diagonal pair sum in Eqs. 8-10."""
    mass = p.sum(1, keepdim=True)
    square = (p*p).sum(1, keepdim=True)
    heat = (p*m).sum(1, keepdim=True)
    if coupling == "printed":
        # Include every j, then remove the p_i^2 m_i diagonal.
        bias = .5*(m*mass+heat)-p*m
    elif coupling == "difference":
        # Antisymmetric response that amplifies a front ahead of its heat.
        bias = .5*(m*mass-heat)
    else:
        raise ValueError(f"Unknown thermal coupling {coupling}")
    return p*(p*mass-square+bias)


def advance(p, t, spec, valid=None):
    m = (spec.alpha/math.pi)*torch.atan(spec.sensitivity*t)
    speed = spec.thickness**2*laplace(p, valid)+phase_force(p, m, spec.coupling)
    q = (p+spec.dt/spec.tau*speed).clamp_min(0.)
    q = q/q.sum(1, keepdim=True).clamp_min(1.e-12)
    return q, t+spec.dt*laplace(t, valid)+(q-p)


def front(seed, spec, valid=None, limit=1200):
    """Equation 11 to first coverage. Freeze each board at its own stopping time."""
    if not 0 < spec.fill < 1:
        raise ValueError("Fill threshold must lie between zero and one")
    a = seed
    done = torch.zeros(a.size(0), dtype=torch.bool, device=a.device)
    finish = torch.zeros_like(done, dtype=torch.int64)
    for k in range(limit):
        unfilled = a.amax(1, keepdim=True) < spec.fill
        if valid is not None:
            unfilled &= valid
        done = ~unfilled.flatten(1).any(1)
        if k % 16 == 0 and bool(done.all()):
            break
        finish += (~done).long()
        d = laplace(a, valid)+(spec.activate+spec.inhibit)*a-spec.inhibit*a.sum(1, keepdim=True)
        a = torch.where(done[:, None, None, None], a, (a+spec.dt*d).clamp(0, 1))
        if spec.start == "pinned":
            a = torch.maximum(a, seed)
    if not bool(done.all()):
        raise RuntimeError("The reaction front did not fill the board")
    return a, finish


def noise_field(labels, n, seed, amplitude, samples):
    """Displace the interface with two sinusoidal families per piece."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(labels.shape, np.float32)
    values = np.empty((n, *labels.shape), np.float32)
    for i in range(n):
        live = (labels == i).astype(np.uint8)
        d = cv2.distanceTransform(live, cv2.DIST_L2, 5)
        d -= cv2.distanceTransform(1-live, cv2.DIST_L2, 5)
        for period, height in ((.89, .089), (.245, .029)):
            a, b = rng.uniform(0., 2.*math.pi, 2)
            along = x*math.cos(a)+y*math.sin(a)
            d += amplitude*height*samples*np.sin(along*(2.*math.pi/(period*samples))+b)
        values[i] = d
    return values.argmax(0)


def initial(panel, anchors=()):
    mask = np.zeros((len(panel.views), *panel.shape), np.float32)
    valid = panel.inside.copy().astype(bool)
    for i, v in enumerate(panel.views):
        if i in anchors:
            valid[v.rect] &= v.distance <= 0
        else:
            mask[i][v.rect] = v.distance > 0
    mask[:, ~valid] = 0
    return mask, valid


@torch.no_grad()
def fields(panels, spec, seeds, device, fixed=None, start=None, snapshots=None, layouts=None):
    """Return scores and fill iterations. Override start only for hybrid examples."""
    if not (0 < spec.dt <= .24 and spec.dt*spec.thickness**2/spec.tau < .25):
        raise ValueError("Unstable Euler diffusion step")
    if fixed is None:
        fixed = [() for _ in panels]
    masks, valid = zip(*(initial(panel, ids) for panel, ids in zip(panels, fixed)))
    free = np.stack(valid)
    wall = None if free.all() else torch.as_tensor(free[:, None], device=device)
    n = len(panels[0].views)
    if start is None and spec.start in ("distance", "route"):
        from seams.competition import contest, bids
        from seams.corridors import corridors
        start = []
        if layouts is None:
            raise ValueError("Provide the original layout for a shape-aware start")
        for panel, layout, lock in zip(panels, layouts, fixed):
            values = (corridors(layout, panel, size=1.1, avoid=1.) if spec.start == "route"
                      else bids(panel, "distance"))
            start.append(contest(layout, panel, values, lock, factor=1)[0])
        start = np.stack(start)
    if start is None:
        a, counts = front(torch.as_tensor(np.stack(masks), device=device), spec, wall)
        start = a.argmax(1).cpu().numpy()
    else:
        counts = torch.zeros(len(start), dtype=torch.int64)
    if snapshots is not None:
        snapshots["front"] = start.copy()
    if spec.noise:
        start = np.stack([noise_field(piece, n, key, spec.noise, panel.samples)
                          for piece, key, panel in zip(start, seeds, panels)])
    start = torch.as_tensor(start, device=device)
    p = (start[:, None] == torch.arange(n, device=device)[None, :, None, None]).float()
    if wall is not None:
        p = p*wall
    t = spec.temperature*(1.-2.*p)
    if snapshots is not None:
        snapshots[0] = p.argmax(1).cpu().numpy()
    for k in range(spec.steps):
        p, t = advance(p, t, spec, wall)
        if snapshots is not None and (k+1 in (24, 48, 96, 192, 384, spec.steps)):
            snapshots[k+1] = p.argmax(1).cpu().numpy()
    if not torch.isfinite(p).all():
        raise FloatingPointError("Nonfinite phase")
    return p.cpu().numpy(), counts.tolist()


def vectorize(layout, panel, scores, anchors=(), factor=3, **options):
    """Use the common contour extraction. Compete on every phase at all pixels."""
    from seams.grow import _render
    shape = tuple(v*factor for v in panel.shape)
    step = panel.step/factor
    labels = np.full(shape, -1, np.int32)
    high = np.full(shape, -np.inf, np.float32)
    locked = np.full(shape, -1, np.int32)
    for i, values in enumerate(scores):
        if i in anchors:
            locked[_render(layout.targets[i], shape, step)[0] > 0] = i
            continue
        enlarged = cv2.resize(values, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        take = enlarged > high
        labels[take] = i
        high[take] = enlarged[take]
    labels[locked >= 0] = locked[locked >= 0]
    if not panel.inside.all():
        outside = _render(layout.domain, shape, step)[0] == 0
        labels[outside] = -1
        locked[outside] = -1
    return project(layout, labels, step, locked, anchors=anchors, **options)


def grow(layout, style="paper", seed=0, anchors=(), device=None, samples=32, **kwargs):
    """One board, CPU or CUDA. Use fields() to amortize batches of equal size."""
    panel = Atlas(layout, samples=samples)
    spec = STYLES[style] if isinstance(style, str) else style
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    scores, _ = fields([panel], spec, [seed], device, [anchors], layouts=[layout])
    return vectorize(layout, panel, scores[0], anchors=anchors, **kwargs)
