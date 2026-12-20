"""Measure the exported drawing, independently of training tensors and logits."""
import numpy as np
import shapely as sh
from seams.board import Board
from seams.drawing import export_svg, readback
from seams.metrics import summary, allocation, width_mask
from seams.slide import assess


def roundtrip(board, faces=None):
    if faces is None:
        faces = board.faces
    svg = export_svg(board, faces)
    info, parts, boundary = readback(svg, len(faces), like=faces)
    return Board(parts, board.targets, board.openings, board.names, boundary), info


def gaps(board):
    """Distinguish a free gap from preserving the drawing around it."""
    f, t = board.faces, board.targets
    ink = sh.area(sh.intersection(f, t))/sh.area(t)
    shares, _ = allocation(board)
    who = np.array([o.owner for o in board.openings], dtype=int)
    winner = shares.argmax(1)
    single = shares.max(1) >= .75
    sound = width_mask(f)
    retained = ink >= .90
    intact = single & retained[who]
    robust = intact & sound[who] & sound[winner]
    # The entire hull excess supplies a second, unsampled silhouette measure.
    # Exclude negligible pockets and area outside the design.
    concavity = sh.difference(sh.intersection(sh.convex_hull(t), board.domain), t)
    room = sh.area(concavity)
    use = room > sh.area(t)*.05
    filled = sh.area(sh.intersection(f[use], concavity[use]))
    return dict(preserved=int(retained.sum()), intact=int(intact.sum()),
                robust=int(robust.sum()), ink10=float(np.quantile(ink, .1)),
                hollow=float((1.-filled/room[use]).mean()) if use.any() else None,
                eligible_hollows=int(use.sum()))


def motion(faces, travel=(.5, 1.), kerf=.25):
    """Account for a split or erased face as a failure, never an interlock."""
    out = {"motion_valid": True}
    try:
        by_length = assess(faces, kerf=kerf, travel=travel)
    except ValueError as exc:
        if not str(exc).startswith("Kerf erased"):
            raise
        out["motion_valid"] = False
        by_length = {d: dict(all_groups=False, open_degrees=360.,
                             blocked=0, participants=0) for d in travel}
    for d, r in by_length.items():
        key = str(int(round(d*1000)))
        out.update({"all_"+key: int(r["all_groups"]),
                    "free_"+key: float(r["open_degrees"]),
                    "blocked_"+key: r["blocked"],
                    "engaged_"+key: r["participants"]})
    return out


def inspect(board, faces=None, slides=True):
    """Use only the coordinates re-read from the exact seven-decimal SVG."""
    b, exported = roundtrip(board, faces)
    stats = summary(b, post=True)
    stats["opened_ring"] = bool(getattr(board, "opened_ring", False))
    stats.update(gaps(b))
    stats.update(exported)
    if slides:
        stats.update(motion(b.faces))
    return stats
