"""Local, dimensionless descriptors for deciding which growth to check first.

The reference outcome uses vector geometry. This module only rasterizes small
neighbourhoods and reads the old partition. It never calls the verifier.
"""
import cv2
import numpy as np
from .board import coordinates
from .guard import State


def _fill(x, original, step, shape):
    mask = np.zeros(shape, np.uint8)
    if len(x) >= 3:
        pts = np.rint(((x-original)*step-.5)*8.).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1, shift=3)
    return mask


def _length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _area(p):
    a, b = p.T
    return .5 * abs(float(a @ np.roll(b, 1) - b @ np.roll(a, 1)))


def _ratio(x, y):
    return x / max(y, 1e-8)


def _components(x):
    return min(cv2.connectedComponents(x, connectivity=4)[0]-1, 4)


class Patch:
    """One view includes the two full pieces and their targets."""
    def __init__(self, state, k, j, pitch):
        op = state.board.openings[k]
        self.ids = (op.owner, j)
        a = np.vstack([state.vertices[t] for t in self.ids]+[op.path])
        lo, hi = a.min(axis=0)-2.5, a.max(axis=0)+2.5
        self.step = min(224./max(hi-lo), 1./pitch)
        self.origin = lo
        self.shape = tuple(np.ceil((hi-lo)[::-1]*self.step).astype(int))
        self.radius = (state.limits.core_mm + .5*state.limits.kerf_mm)*self.step
        self.old = []
        self.probes = []
        self.target = []
        self.iou = []
        for t in self.ids:
            a = self.render(state.vertices[t])
            target = self.render(coordinates(state.board.targets[t]))
            self.old.append(a)
            self.target.append(target)
            self.iou.append(self.overlap(a, target))
            tests = []
            for p in state.by_face[t]:
                mask = state.windows[p]
                if mask.geom_type != "Polygon" or mask.is_empty:
                    continue
                pixels = np.flatnonzero(self.render(coordinates(mask)))
                if len(pixels):
                    tests.append((int(p), pixels, int(a.ravel()[pixels].sum()),
                                  state.clear[p], mask.area/state.area[p]))
            self.probes.append(tests)

    def render(self, x):
        return _fill(x, self.origin, self.step, self.shape)

    def overlap(self, a, b):
        return cv2.countNonZero(a & b) / max(cv2.countNonZero(a | b), 1)

    def evaluate(self, state, k, move):
        threshold = state.limits.fraction
        view = []
        clear = 0.
        f = []
        for n, x in enumerate((move.left, move.right)):
            m = self.render(x)
            view.append(m)
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            core = (dist > self.radius).astype(np.uint8)
            pieces = _components(core)
            reach = cv2.distanceTransform(1-core, cv2.DIST_L2, 5)
            extension = min(8., cv2.minMaxLoc(reach, mask=m)[1]/self.step)
            other = 1.
            for p, pixels, count, value, frac in self.probes[n]:
                after = value + frac*(count-int(m.ravel()[pixels].sum()))/len(pixels)
                if p == k:
                    clear = after
                elif value >= threshold:
                    other = min(other, after)
            t = self.ids[n]
            new_iou = self.overlap(m, self.target[n])
            d_iou = new_iou-self.iou[n] + state.iou[t]-state.initial_iou[t]
            f.extend((d_iou, other, pieces, extension, self.iou[n],
                      _ratio(cv2.countNonZero(m), cv2.countNonZero(self.old[n])),
                      cv2.countNonZero(m ^ self.old[n])/max(cv2.countNonZero(m), 1)))
        mismatch = cv2.countNonZero((view[0] | view[1]) ^ (self.old[0] | self.old[1]))
        f.extend((clear, mismatch/(self.step**2), min(f[0], f[7]), min(f[1], f[8]),
                  max(abs(f[2]-1), abs(f[9]-1)), max(f[3], f[10])))
        return f


NAMES = [name+"_"+side for side in ("a", "b")
         for name in ("change", "reserve", "components", "reach",
                      "overlap", "area_ratio", "changed_area")]
NAMES += ["free", "mismatch", "worst", "reserve", "split", "extension",
          "curved", "radius", "width", "depth", "flare", "skew", "gate",
          "old_length", "new_length", "step", "relative_radius", "bend",
          "reach", "gap", "clear_before", "advance", "walk", "axis", "side",
          "old_area", "turn", "kink", "backtrack", "delta_area", "margin"]


def describe(state: State, k, proposals, pitch=.36):
    views = {}
    out = []
    p = state.board.openings[k]
    h = p.height
    start, mouth = p.path[[0, -1]]
    size = np.linalg.norm(start-mouth)
    forward = (mouth-start)/size
    side = np.array([-forward[1], forward[0]])
    for m in proposals:
        j = m.receiver
        if j not in views:
            views[j] = Patch(state, k, j, pitch)
        f = views[j].evaluate(state, k, m)
        segment = m.arc[-1]-m.arc[0]
        gate = (m.arc[0]+m.arc[-1])/2
        span = np.linalg.norm(segment)
        dist = np.linalg.norm(gate-start)
        old = _length(m.old)
        new = _length(m.arc)
        v = np.diff(m.arc, axis=0)
        v /= np.maximum(1e-9, np.linalg.norm(v, axis=1, keepdims=True))
        angle = np.arccos(np.clip(np.sum(v[1:]*v[:-1], axis=1), -1., 1.))
        along = (m.arc-start)@forward
        f.extend((float(m.flare > 0), m.radius/p.radius, m.radius/h, m.advance, m.flare,
                  m.skew, span/h, old/h, new/h, (new-old)/h, m.radius/1.625,
                  _ratio(old, span), dist/h, size/h, state.clear[k], along.min()/h,
                  _length(p.path)/h, (gate-mouth)@forward/h, (gate-mouth)@side/h,
                  _area(m.old)/h**2, angle.sum(), angle.max(initial=0.),
                  np.abs(np.diff(along)).sum()/h, _area(np.vstack([m.old, m.arc[::-1]]))/h**2,
                  (f[14]-state.limits.fraction)))
        out.append(f)
    return np.asarray(out, np.float32).reshape(-1, len(NAMES))


def heuristic(x):
    """Rank by a cheap raster test and the smaller estimated overlap change."""
    error = (np.maximum(.65-x[:, 14], 0.) + np.maximum(.65-x[:, 17], 0.)
             + .15*x[:, 18] + .12*np.maximum(x[:, 19]-3.625, 0.)
             + .04*np.minimum(x[:, 15], 3.))
    return np.minimum(x[:, 16], 0.) - error
