"""Grow a library of small, independently interlocking sectors that can be rearranged."""

import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from shapely import affinity
from threadpoolctl import threadpool_limits

from scripts.gallery import ROOT, art, outline
from seams.anchors import breathe
from seams.board import save
from seams.competition import Field
from seams.fasten import close_contacts
from seams.guard import Limits
from seams.metrics import width_mask
from seams.modules import Rosette
from seams.nesting import compose
from seams.pack import pack
from seams.relax import relax
from seams.slide import assess
from seams.witness import repair


def motif(template, idx):
    # All tiles share one size and the same six mating arcs.
    width = {
        5: 48,
        9: 48,
        10: 53,
        14: 52,
        20: 43,
        26: 44,
        31: 48,
        34: 44,
        37: 39,
        38: 39,
        39: 39,
        41: 42,
    }[idx]
    p = outline(idx, width * template.r / 54, 0.34)
    p = breathe(p, 4.35)
    center = template.offset - np.array(p.centroid.coords[0])
    p = affinity.translate(p, *center)
    for frac in [1.0, 0.94, 0.88, 0.84]:
        q = affinity.scale(p, frac, frac, origin=tuple(template.offset))
        for dx, dy in [
            (0, 0),
            (-2.0, 0.0),
            (2.0, 0.0),
            (0.0, 2.0),
            (0.0, -2.0),
            (-1.0, 1.0),
            (-2.0, -2.0),
            (2.0, 2.0),
        ]:
            candidate = affinity.translate(q, dx, dy)
            if (
                template.domain.contains(candidate)
                and candidate.distance(template.domain.boundary) >= 5.0
            ):
                return candidate
    raise ValueError(f"No room around {idx}")


def tile(template, idx, n, seed, net):
    glyph = motif(template, idx)
    shapes = [art(i) for i in [31, 41, 20, 37, 5, 39, 26, 38, 34]]
    region = template.domain.difference(glyph)
    layout = pack(shapes, region, n - 1, seed, upright=False, steps=77)
    board, g, pins = compose(
        [layout], net, [0], resolution=3.87, neck=2.14, blur=0.86, fixed=[(0, glyph, art(idx).name)]
    )
    f, _ = relax(board.faces, 4.30, 16, 0.55, 0.23)
    f = template.join(f)
    if not width_mask(f, Limits(kerf_mm=0.34)).all():
        raise ValueError("Pinch at edge")
    board = replace(board, faces=f, domain=template.domain)
    board.audit()
    f, details = close_contacts(board, g, pins, seed, effort=4, maximum=3)
    board = replace(board, faces=f)
    f, record = repair(board, g, pins, seed + 511, 0.30, 0.50, effort=6, rounds=5, held=0.948)
    for r in (0.2, 0.25, 0.30):
        if not width_mask(f, Limits(kerf_mm=r)).all():
            raise ValueError("Width")
    result = assess(f, 0.3, travel=(0.5,))[0.5]
    if not result["all_groups"]:
        raise ValueError("Mobility %.1f" % (result["open_degrees"]))
    board = replace(board, faces=f)
    board.audit()
    return board, dict(
        source=idx,
        seed=seed,
        count=n,
        protected=list(pins),
        edges=details["joints"],
        changes=len(record),
        pairs=result["blocked"],
    )


def spawn(folder, ids, sizes, tries, seed=7354, r=54, skip=0):
    t = Rosette(r)
    field = Field(ROOT / "weights" / "both-easy-1441.npz")
    folder.mkdir(exist_ok=True, parents=True)
    for i, (idx, count) in enumerate(zip(ids, sizes)):
        if i < skip:
            continue
        output = folder / f"sector-{i:02}"
        if output.with_suffix(".json").exists():
            continue
        ts = time.time()
        for attempt in range(tries):
            key = seed + 100 * i + attempt
            try:
                board, report = tile(t, idx, count, key, field)
            except (ValueError, sh.errors.GEOSException) as exc:
                print(i, idx, key, str(exc)[:65], flush=True)
                if str(exc).startswith("No room"):
                    break
                continue
            print("OK", i, round(time.time() - ts, 2), report, flush=True)
            save(board, output.with_suffix(".npz"))
            output.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
            break


NAMES = [38, 31, 9, 37, 20, 10, 39, 41, 26, 14, 34, 5, 31, 39, 20, 10, 38, 37, 26]
SIZES = [16] + [14] * 6 + [18] * 10 + [17] * 2
EDITION = [
    7354,
    7454,
    7556,
    7654,
    7754,
    7855,
    7955,
    8056,
    8157,
    77421,
    8355,
    77611,
    8555,
    8662,
    8759,
    8856,
    78103,
    9055,
    9157,
]


def replay(folder, count=19):
    template = Rosette()
    folder.mkdir(exist_ok=True, parents=True)
    field = Field(ROOT / "weights" / "both-easy-1441.npz")
    for i, seed in enumerate(EDITION[:count]):
        board, report = tile(template, NAMES[i], SIZES[i], seed, field)
        prefix = folder / f"sector-{i:02}"
        save(board, prefix.with_suffix(".npz"))
        prefix.with_suffix(".json").write_text(json.dumps(report), encoding="utf-8")
        print(i, report, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--sectors", type=int, default=19)
    p.add_argument(
        "--edition", action="store_true", help="Use the archived seeds of the Farlei edition"
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=7354)
    p.add_argument("--tries", type=int, default=14)
    a = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        if a.edition:
            replay(a.dest, a.sectors)
        else:
            spawn(a.dest, NAMES[: a.sectors], SIZES[: a.sectors], a.tries, a.seed, skip=a.start)
