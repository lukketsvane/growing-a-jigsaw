"""Independent vector measurements. Raster training logits never enter here."""
import shapely as sh
import numpy as np
from .board import masks, audit
from .guard import Limits


def width_mask(faces, limits=Limits()):
    """Vectorized equivalent of guard.sound, one mark per piece."""
    post = sh.buffer(faces, -.5*limits.kerf_mm, quad_segs=12)
    core = sh.buffer(post, -limits.core_mm, quad_segs=12)
    reach = sh.buffer(core, limits.core_mm+limits.reach_mm, quad_segs=12)
    return ((sh.get_type_id(post) == 3) & ~sh.is_empty(post) &
            (sh.get_type_id(core) == 3) & ~sh.is_empty(core) & sh.covers(reach, post))


def allocation(board, faces=None, inset=0.):
    """Fraction matrix for each mark by each *other* piece and its owner."""
    if faces is None:
        faces = board.faces
    windows, total = masks(board)
    owner = np.array([o.owner for o in board.openings], dtype=int)
    if inset:
        faces = sh.buffer(faces, -inset, quad_segs=12)
    shares = np.zeros((len(owner), len(faces)))
    a, b = sh.STRtree(faces).query(windows)
    shares[a, b] = sh.area(sh.intersection(windows[a], faces[b]))/total[a]
    own = shares[np.arange(len(owner)), owner]
    shares[np.arange(len(owner)), owner] = 0.
    return shares, own


def summary(board, faces=None, post=False):
    if faces is None:
        faces = board.faces
    check = audit(faces, board.domain)
    widths = width_mask(faces)
    area = sh.area(faces)
    incoming = sh.area(board.targets)
    common = sh.area(sh.intersection(faces, board.targets))
    iou = common/(area+incoming-common)
    free, own = allocation(board, faces)
    one = free.max(1)
    ok = one >= .75
    complete = np.ones(len(faces), dtype=bool)
    np.logical_and.at(complete, [p.owner for p in board.openings], ok)
    result = dict(n=len(faces), gaps=len(one), single=int(ok.sum()),
                  unoccupied=int((free.sum(1) >= .75).sum()),
                  mean_share=float(one.mean()) if len(one) else None,
                  complete=int(complete.sum()), iou=float(iou.mean()),
                  recall=float((common/incoming).mean()), width=int(widths.sum()),
                  outline_mm=float(sh.length(board.domain)),
                  inside_mm=float((sh.length(faces).sum()-sh.length(board.domain))*.5),
                  area_error=check["area_error_mm2"], difference=check["difference_mm2"])
    if post:
        after, _ = allocation(board, faces, .125)
        result["after"] = int((after.max(1) >= .75).sum())
    return result
