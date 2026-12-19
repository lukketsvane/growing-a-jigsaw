"""Represent an unlabelled pack with one view per silhouette.

Distances are in units of sqrt(area / number of pieces). Each view contains
the same channels. There is no channel per possible neighbour.
"""
from dataclasses import dataclass
import cv2
import numpy as np
import shapely as sh
from .board import coordinates

CHANNELS = ("distance", "edge", "recess", "stroke", "rival_distance",
            "rival_edge", "rival_stroke", "rival_recess", "wall", "radius")
CLIP = .75
SAMPLES = 32


@dataclass
class View:
    rect: tuple
    distance: np.ndarray
    hollow: np.ndarray
    stroke: np.ndarray


def _render(x, shape):
    y = np.rint((x-.5)*8.).astype(np.int32)
    a = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [y], 1, shift=3)
    return a


def _raw(points, shape, axes, step):
    mask = _render(points, shape)
    hull = np.zeros_like(mask)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.rint((points-.5)*8).astype(np.int32)), 1, shift=3)
    hull = (hull & (1-mask)).astype(np.float32)
    slot = np.zeros(shape, np.uint8)
    for xy, r in axes:
        # Draw on a finer grid to preserve narrow channels and avoid axis bias.
        p = np.rint((xy-.5)*8).astype(np.int32)
        cv2.polylines(slot, [p], False, 255, max(1, round(2*r)), lineType=cv2.LINE_AA, shift=3)
    inside = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    outside = cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)
    sdf = (inside-outside+.5-mask.astype(np.float32))/step
    return (np.clip(sdf/CLIP, -1., 1.), cv2.GaussianBlur(hull, (0, 0), .8),
            cv2.GaussianBlur(slot.astype(np.float32)/255, (0, 0), .62))


class Atlas:
    """Precompute the strongest two distances and pooled negative space."""
    def __init__(self, layout, samples=SAMPLES, dense=False):
        self.samples = samples
        self.pitch = np.sqrt(layout.area/len(layout.targets))
        self.domain = layout.domain
        w, h = self.domain.bounds[2:]
        size = np.maximum(8, np.rint(np.array([w, h])*samples/self.pitch)).astype(int)
        self.shape = tuple(size[::-1])
        self.step = np.array([w, h])/size
        self.inside = (np.ones(self.shape, np.uint8) if self.domain.equals(sh.box(0., 0., w, h))
                       else _render(coordinates(self.domain)/self.step, self.shape))
        self.wall = cv2.distanceTransform(np.pad(self.inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        self.wall = np.clip(1.-self.wall/(.48*samples), 0., 1.)
        self.best = np.full(self.shape, -1., np.float32)
        self.second = self.best.copy()
        self.who = np.full(self.shape, -1, np.int32)
        self.strokes = np.zeros(self.shape, np.float32)
        self.recesses = self.strokes.copy()
        self.views = []
        axes = [[] for _ in layout.targets]
        for op in layout.openings:
            axes[op.owner].append((op.path/self.step, op.radius*samples/self.pitch))
        for i, t in enumerate(layout.targets):
            x = coordinates(t)/self.step
            if dense:
                lo, hi = np.array([0, 0]), size
            else:
                lo = np.maximum(0, 4*np.floor((x.min(0)-1.04*samples)/4).astype(int))
                hi = np.minimum(size, 4*np.ceil((x.max(0)+1.04*samples)/4).astype(int))
            if np.any(hi-lo < 2):
                raise ValueError("A silhouette is entirely outside the design")
            area = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
            d, hollow, mark = _raw(x-lo, tuple((hi-lo)[::-1]),
                                   [(q-lo, r) for q, r in axes[i]], samples)
            self.views.append(View(area, d, hollow, mark))
            top = self.best[area]
            self.second[area] = np.maximum(self.second[area], np.minimum(top, d))
            self.who[area][top < d] = i
            top[:] = np.maximum(top, d)
            self.strokes[area] += mark
            self.recesses[area] += hollow

    def channels(self, i):
        v = self.views[i]
        k = v.rect
        radius = min(1., 1.625/(self.pitch*.1))
        other = np.where(self.who[k] == i, self.second[k], self.best[k])
        a = np.stack((v.distance, CLIP/.08*v.distance, v.hollow, v.stroke,
                      other, CLIP/.08*other, self.strokes[k]-v.stroke,
                      self.recesses[k]-v.hollow, self.wall[k], np.full_like(other, radius)))
        # Identical quantization at training and inference.
        return np.rint(np.clip(a, -1., 1.)*127.).astype(np.int8)

    def coordinates_of(self, layout):
        """Fifteen equally credited samples form one weak label per recess."""
        owners, sites = [], []
        for p in layout.openings:
            u, v = p.path[[0, -1]]
            t = np.linspace(0., 1., 5)
            n = (v-u)[::-1]*[1., -1.]
            n /= max(np.linalg.norm(n), 1e-8)
            mid = u+t[:, None]*(v-u)
            points = np.vstack([mid, mid+.62*p.radius*n, mid-.62*p.radius*n])
            xy = np.floor(points/self.step).astype(int)
            if np.any(xy < 0) or np.any(xy >= self.shape[::-1]):
                continue
            if not self.inside[xy[:, 1], xy[:, 0]].all():
                continue
            owners.append(p.owner)
            sites.append(xy[:, 1]*self.shape[1]+xy[:, 0])
        return np.asarray(owners, int), np.asarray(sites, int).reshape(-1, 15)
