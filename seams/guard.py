"""The learned ordering has no authority over topology or eligibility."""
from dataclasses import dataclass
import numpy as np
import shapely as sh
from .board import masks, scores, coordinates
from .moves import boundary_index, index_update, candidates


@dataclass(frozen=True)
class Limits:
    fraction: float = .65
    kerf_mm: float = .25
    core_mm: float = 1.50
    reach_mm: float = 2.
    loss: float = .06


@dataclass
class Verdict:
    reason: str
    iou: object = None
    clear: object = None
    faces: object = None

    @property
    def ok(self):
        return self.reason == "pass"


def sound(faces, limits):
    post = sh.buffer(faces, -.5*limits.kerf_mm, quad_segs=12)
    if np.any(sh.is_empty(post) | (sh.get_type_id(post) != 3)):
        return False
    core = sh.buffer(post, -limits.core_mm, quad_segs=12)
    if np.any(sh.is_empty(core) | (sh.get_type_id(core) != 3)):
        return False
    envelope = sh.buffer(core, limits.core_mm+limits.reach_mm, quad_segs=12)
    return bool(sh.covers(envelope, post).all())


class State:
    def __init__(self, board, limits=Limits()):
        self.board = board
        self.limits = limits
        self.faces = board.faces.copy()
        self.vertices = [coordinates(p) for p in self.faces]
        self.index = boundary_index(self.vertices)
        self.windows, self.area = masks(board)
        self.owners = np.array([p.owner for p in board.openings], dtype=int)
        self.by_face = [np.flatnonzero(self.owners == i) for i in range(len(self.faces))]
        self.clear, _, self.iou = scores(board)
        self.initial_iou = self.iou.copy()

    def candidates(self, k):
        return list(candidates(self.board.openings[k], self.vertices, self.index))

    def verify(self, k, move):
        threshold = self.limits.fraction
        if self.clear[k] >= threshold:
            return Verdict("open")
        pair = [move.owner, move.receiver]
        faces = np.array([sh.Polygon(move.left), sh.Polygon(move.right)], dtype=object)
        if not (sh.is_valid(faces).all() and sh.is_ccw(sh.get_exterior_ring(faces)).all()):
            return Verdict("topology")
        a, b = [self.by_face[j] for j in pair]
        ids = np.r_[a, b]
        owners = np.repeat(faces, (len(a), len(b)))
        clear = sh.area(sh.difference(self.windows[ids], owners))/self.area[ids]
        if clear[ids == k][0] < threshold:
            return Verdict("miss")
        if np.any((clear < threshold) & (self.clear[ids] >= threshold)):
            return Verdict("collateral")
        targets = self.board.targets[pair]
        common = sh.area(sh.intersection(faces, targets))
        iou = common / (sh.area(faces)+sh.area(targets)-common)
        if np.any(iou < self.initial_iou[pair] - self.limits.loss):
            return Verdict("fidelity")
        if not sound(faces, self.limits):
            return Verdict("width")
        return Verdict("pass", iou, (ids, clear), faces)

    def commit(self, move, verdict):
        if not verdict.ok:
            raise ValueError("This edit failed validation")
        pair = [move.owner, move.receiver]
        self.faces[pair] = verdict.faces
        self.iou[pair] = verdict.iou
        ids, clear = verdict.clear
        self.clear[ids] = clear
        for i, x in zip(pair, (move.left, move.right)):
            index_update(self.index, self.vertices, i, x)
