"""Portable input format. Lengths are in millimetres. No model-specific IDs."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import shapely as sh


@dataclass(frozen=True)
class Opening:
    owner: int
    path: np.ndarray
    radius: float
    height: float


@dataclass
class Board:
    faces: np.ndarray
    targets: np.ndarray
    openings: list[Opening]
    names: str
    domain: object

    def audit(self):
        n = len(self.faces)
        if n != len(self.targets) or n != len(self.names) or not n:
            raise ValueError("Provide one target and one symbol per face")
        if not (sh.is_valid(self.targets).all() and (sh.area(self.targets) > 0).all()):
            raise ValueError("Invalid target")
        for p in self.openings:
            if not (0 <= p.owner < n and p.height > 0 and p.radius > 0
                    and np.isfinite([p.radius, p.height]).all()
                    and len(p.path) >= 2 and np.isfinite(p.path).all()
                    and np.linalg.norm(p.path[-1] - p.path[0]) > 1e-8):
                raise ValueError("Invalid probe")
        return audit(self.faces, self.domain)


def audit(faces, domain):
    if (not sh.is_valid(domain) or domain.is_empty or not sh.is_valid(faces).all()
            or sh.is_empty(faces).any() or (sh.get_type_id(faces) != 3).any()
            or np.any(sh.get_num_interior_rings(faces))):
        raise ValueError("Expected simple, nonempty faces without holes")
    if not sh.coverage_is_valid(faces):
        raise ValueError("The partition has mismatched boundaries or overlaps")
    union = sh.coverage_union_all(faces)
    delta = union.symmetric_difference(domain).area
    error = abs(float(np.sum(sh.area(faces))) - domain.area)
    if max(delta, error) > max(1e-7, 1e-10 * domain.area):
        raise ValueError("Coverage failure")
    return dict(count=len(faces), difference_mm2=delta, area_error_mm2=error)


def coordinates(poly):
    """Counterclockwise exterior without a repeated final vertex."""
    ring = poly.exterior
    a = sh.get_coordinates(ring)[:-1]
    return a if ring.is_ccw else a[::-1].copy()


def _flatten(paths):
    return np.concatenate(paths), np.cumsum([len(x) for x in paths])[:-1]


def save(board, path):
    board.audit()
    fv, fi = _flatten([coordinates(p) for p in board.faces])
    tv, ti = _flatten([coordinates(p) for p in board.targets])
    pv, pi = _flatten([p.path for p in board.openings] or [np.empty((0, 2))])
    data = [(p.owner, p.radius, p.height) for p in board.openings]
    np.savez_compressed(path, version=1, fv=fv, fi=fi, tv=tv, ti=ti,
                        pv=pv, pi=pi, info=np.asarray(data), names=board.names,
                        domain=np.frombuffer(board.domain.wkb, dtype=np.uint8))


def load(path):
    with np.load(Path(path), allow_pickle=False) as z:
        if int(z["version"]) != 1:
            raise ValueError("Unsupported board version")
        polys = lambda key: np.array([sh.Polygon(a) for a in
                                      np.split(z[key+"v"], z[key+"i"])], dtype=object)
        ops = [Opening(int(i), p, float(r), float(h))
               for p, (i, r, h) in zip(np.split(z["pv"], z["pi"]), z["info"])]
        board = Board(polys("f"), polys("t"), ops, str(z["names"]),
                      sh.from_wkb(z["domain"].tobytes()))
    board.audit()
    return board


def masks(board):
    """Clip free space at the boundary, retaining the full probe denominator."""
    p = np.array([sh.buffer(sh.LineString(o.path), o.radius, quad_segs=8)
                  for o in board.openings], dtype=object)
    return sh.intersection(p, board.domain), sh.area(p)


def scores(board, faces=None):
    if faces is None:
        faces = board.faces
    clipped, area = masks(board)
    owner = np.array([p.owner for p in board.openings], dtype=int)
    clear = sh.area(sh.difference(clipped, faces[owner])) / area
    per = np.ones(len(faces))
    np.minimum.at(per, owner, clear)
    common = sh.area(sh.intersection(faces, board.targets))
    iou = common / (sh.area(faces) + sh.area(board.targets) - common)
    return clear, per, iou
