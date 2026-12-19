"""A proposal grows one neighbour into a recess of another along a shared arc.

An arc can be replaced only where the opposite face traverses the same vertices
in reverse. Everything beyond the two endpoints is copied bit for bit.
"""
from dataclasses import dataclass
import numpy as np
import shapely as sh

_EPS = 1e-10
_THETA = np.linspace(np.pi, 0, 15)
_CAP = np.column_stack([np.cos(_THETA), np.sin(_THETA)])
_T = np.linspace(0, 1, 10)[:, None]
_BEZ = np.hstack([(1-_T)**3, 3*(1-_T)**2*_T, 3*(1-_T)*_T**2, _T**3])


def _unit(a):
    return a / max(np.linalg.norm(a), _EPS)


def _left(a):
    return np.array([-a[1], a[0]])


@dataclass
class Move:
    owner: int
    receiver: int
    old: np.ndarray
    arc: np.ndarray
    left: np.ndarray
    right: np.ndarray
    radius: float
    advance: float
    flare: float
    skew: float


def boundary_index(vertices):
    return {(tuple(a), tuple(b)): (i, k)
            for i, x in enumerate(vertices) for k, (a, b) in
            enumerate(zip(x, np.roll(x, -1, axis=0)))}


def index_update(index, vertices, i, replacement):
    x = vertices[i]
    for a, b in zip(x, np.roll(x, -1, axis=0)):
        del index[(tuple(a), tuple(b))]
    vertices[i] = replacement
    for k, (a, b) in enumerate(zip(replacement, np.roll(replacement, -1, axis=0))):
        index[(tuple(a), tuple(b))] = i, k


def shared_runs(owner, vertices, index):
    x = vertices[owner]
    n = len(x)
    others = [index.get((tuple(b), tuple(a)), (-1, -1))
              for a, b in zip(x, np.roll(x, -1, axis=0))]
    starts = [k for k, (j, t) in enumerate(others)
              if j != others[k-1][0] or
              (j >= 0 and (t+1) % len(vertices[j]) != others[k-1][1])]
    for k, start in enumerate(starts):
        other, first = others[start]
        if other < 0:
            continue
        count = (starts[(k+1) % len(starts)] - start) % n
        if not count:
            continue
        yield other, start, first, x[np.arange(start, start+count+1) % n]


def _gate(run, probe):
    # Find the point on the shared arc directly in front of this opening.
    p, mouth = probe.path[[0, -1]]
    a = _unit(mouth-p)
    h = probe.height
    diff = np.diff(run, axis=0)
    lengths = np.linalg.norm(diff, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    t = run - mouth
    u = t @ a
    v = t @ _left(a)
    out = np.stack([u * .6, v], 1)
    step = np.diff(out, axis=0)
    f = np.clip(-np.sum(out[:-1]*step, 1) / (np.sum(step*step, 1)+_EPS), 0, 1)
    delta = out[:-1]+f[:, None]*step
    cost = np.linalg.norm(delta, axis=1)
    i = int(cost.argmin())
    c = run[i]+f[i]*diff[i]
    if cost[i] > .43*h or np.linalg.norm(c-p) > .84*h:
        return
    return float(cost[i]), cumulative, float(cumulative[i]+f[i]*lengths[i])


def _arc(a, b, p, stem, radius, skew):
    # Join two cubic shoulders to a semicircular tip.
    waist = (b+a)/2
    normal = _unit(.52*stem + .48*_unit(p-waist))
    axis = -_left(normal)
    end = p + radius * skew * axis
    cap = end + radius * (_CAP @ np.stack([axis, normal]))
    cap[0] = end-radius*axis
    cap[-1] = end+radius*axis
    tangent = _unit(b-a)
    def side(x, y, sign):
        span = np.linalg.norm(x-y)
        elbow = min(.43*span, .89*radius)
        lift = min(.40*span, max(.6*radius, .48*abs((y-x)@normal)))
        return _BEZ @ np.stack([x, x+sign*elbow*tangent, y-lift*normal, y])
    l = side(a, cap[0], 1)
    r = side(b, cap[-1], -1)
    return np.vstack([l[:-1], cap, r[-2::-1]])


def _splice(x, start, length, arc):
    # Exclude old endpoints from the unchanged tail, as the arc contains both.
    tail = x[np.arange(start+length+1, start+len(x)) % len(x)]
    return np.vstack([arc, tail])


def shoulders(probe, vertices, index):
    p, mouth = probe.path[[0, -1]]
    direction = _unit(p-mouth)
    height = probe.height
    runs = []
    for j, s, t, run in shared_runs(probe.owner, vertices, index):
        gate = _gate(run, probe)
        if gate is not None:
            runs.append((*gate, j, s, t, run))
    for cost, distance, center, j, s, t, run in sorted(runs, key=lambda a:a[0])[:3]:
        x = vertices[probe.owner]
        y = vertices[j]
        used = set()
        for scale, flare, advance, skew in STYLES:
            radius = max(1.81, probe.radius*scale)
            radius = round(radius, 5)
            half = max(3.2, flare*radius)
            pivot = center+skew*radius
            lo = max(0, int(np.searchsorted(distance, pivot-half, side="right"))-1)
            hi = min(len(run)-1, int(np.searchsorted(distance, pivot+half)))
            if hi <= lo:
                continue
            key = (lo, hi, radius, advance, skew)
            if key in used:
                continue
            used.add(key)
            a, b = run[lo], run[hi]
            width = np.linalg.norm(b-a)
            if width < radius*1.35 or width > height*.84:
                continue
            q = mouth+advance*(p-mouth)
            aim = q-.5*(a+b)
            if aim@direction < -.025*height or _left(b-a)@aim < -.04*height*width:
                continue
            arc = _arc(a, b, q, direction, radius, skew*.48)
            left = _splice(x, s+lo, hi-lo, arc)
            right = _splice(y, t-hi+1, hi-lo, arc[::-1])
            yield Move(probe.owner, j, run[lo:hi+1], arc, left, right, radius,
                       advance, flare, skew)


STYLES = [(1.22, 1.36, .84, 0.), (1.55, 1.8, .74, 0.),
          (1.26, 1.57, .86, -.81), (1.26, 1.57, .86, .81)]


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _splice_tube(run, tube, tip, radius):
    # Clip the swept contour at a pair of line intersections. Endpoints are
    # computed just once and used in reverse order on the second boundary.
    a = run[:-1, None]
    b = tube[None, :]
    u = run[1:, None] - a
    v = np.roll(tube, -1, axis=0)[None, :] - b
    denom = _cross(u, v)
    good = np.abs(denom) > 1e-10
    denom[~good] = 1.
    d = b-a
    f = _cross(d, v)/denom
    g = _cross(d, u)/denom
    ids, js = np.where(good & (f > 1e-8) & (f <= 1-1e-8) & (g >= 0.) & (g < 1.))
    if len(ids) != 2:
        return
    lo, hi = ids
    if lo == hi and f[lo, js[0]] > f[hi, js[1]]:
        js = js[::-1]
    aa, bb = js
    if aa == bb:
        return
    x, y = run[ids] + f[ids, js, None]*u[ids, 0]
    # The tube is clockwise, so its exterior along the new seam already has
    # the donor on the left. The other way around would add wood to it.
    seg = tube[np.arange(aa+1, aa+1+(bb-aa)%len(tube)) % len(tube)]
    if not len(seg) or np.linalg.norm(seg-tip, axis=1).min() > radius*1.001:
        return
    arc = np.vstack([run[lo], x, seg, y, run[hi+1]])
    return lo, hi+1, arc


def sweeps(probe, vertices, index):
    p, mouth = probe.path[[0, -1]]
    forward = _unit(mouth-p)
    h = probe.height
    routes = []
    for j, s, t, run in shared_runs(probe.owner, vertices, index):
        gate = _gate(run, probe)
        if gate is not None:
            routes.append((gate[0], j, s, t, run))
    for cost, j, s, t, run in sorted(routes, key=lambda a:a[0])[:3]:
        x = vertices[probe.owner]
        y = vertices[j]
        body = sh.buffer(sh.Polygon(y), -1.92, quad_segs=5)
        if body.is_empty:
            continue
        tests = mouth+h*np.array([.13*forward, .07*forward+.20*_left(forward),
                                  .07*forward-.20*_left(forward), .33*forward])
        lines = sh.shortest_line(sh.points(tests), body)
        anchors = sh.get_coordinates(sh.get_point(lines, -1))
        previous = []
        for n, anchor in enumerate(anchors):
            if np.linalg.norm(anchor-mouth) > .67*h:
                continue
            if any(np.linalg.norm(anchor-a) < h*.045 for a in previous):
                continue
            previous.append(anchor)
            for depth, radius in [(.88, 1.82), (1., max(1.95, 1.24*probe.radius)),
                                  (.70, max(1.80, 1.30*probe.radius)), (.76, 1.79)]:
                q = mouth+depth*(p-mouth)
                via = mouth+depth*(probe.path[1:-1]-mouth)
                bend = mouth-forward*min(.065*h, .30*np.linalg.norm(p-mouth))
                path = np.vstack([q, via, bend, anchor])
                ring = sh.buffer(sh.LineString(path), radius, quad_segs=7).exterior
                tube = sh.get_coordinates(ring)[:-1]
                if ring.is_ccw:
                    tube = tube[::-1]
                hit = _splice_tube(run, tube, q, radius)
                if hit is None:
                    continue
                lo, hi, arc = hit
                left = _splice(x, s+lo, hi-lo, arc)
                right = _splice(y, t-hi+1, hi-lo, arc[::-1])
                yield Move(probe.owner, j, run[lo:hi+1], arc, left, right, radius,
                           depth, 0., float(n))


def candidates(probe, vertices, index):
    # Stop at sixteen. Hold four places for shoulder contours.
    from itertools import islice
    yield from islice(sweeps(probe, vertices, index), 12)
    yield from islice(shoulders(probe, vertices, index), 4)
