"""Identify the same opening on the score grid, on the SVG and after inset.

This diagnostic is for square evaluation boards with modest piece counts.
We use inference-time crops, not an easier dense forward pass. Eroding the
grid in pixel space cannot replace independent vector readback.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.certificate import clearance, measure, score_margins, support
from scripts.inspection import roundtrip
from scripts.integrals import encode
from scripts.synthetic import read_layout
from seams.board import masks
from seams.competition import Atlas, Field, bids, contest, project
from seams.metrics import allocation, width_mask


def raster(panel, scores):
    """Complete each crop with an ineligible score and retain its local root."""
    z = np.full((len(scores), *panel.shape), -100.0, np.float64)
    source = z.copy()
    for i, (v, s) in enumerate(zip(panel.views, scores)):
        z[i][v.rect] = s
        source[i][v.rect] = panel.channels(i)[0].astype(np.float64) / 127.0
    return z, source


def marks(layout, side):
    ink, rows = encode(layout, side)
    size = max([1] + [len(z[1]) for z in rows])
    pos = np.zeros((len(rows), size), int)
    mass = np.zeros((len(rows), size))
    owner = []
    for k, (i, ix, area) in enumerate(rows):
        owner.append(i)
        pos[k, : len(ix)] = ix
        mass[k, : len(ix)] = area
    return ink / 255.0, np.array(owner, int), pos, mass


def vector(board):
    f, t = board.faces, board.targets
    ink = sh.area(sh.intersection(f, t)) / sh.area(t)
    shares, own = allocation(board)
    after, _ = allocation(board, inset=0.125)
    sound = width_mask(f)
    return ink, shares, own, after, sound


def diagnostics(layout, model, obs=None, disk=None, extra=0.28, tip=2):
    if not layout.openings:
        return []
    panel = Atlas(layout)
    if panel.shape[0] != panel.shape[1]:
        raise ValueError("This diagnostic expects the square protocol")
    areas = marks(layout, panel.shape[0]) if obs is None else obs
    _, owner, _, weights = areas
    fields = list(bids(panel, model, layout))
    z, source = raster(panel, fields)
    large = panel.channels(0)[9, 0, 0] / 127.0 > 0.625
    if disk:
        from scripts.certificate import disk_support

        guard = float(np.clip(panel.channels(0)[9, 0, 0] / 127.0 * 3.2 * disk + extra, 1.59, 3.4))

        def evaluate(m):
            return disk_support(m, source, guard, tip=tip)
    else:

        def evaluate(m):
            return support(m, source, large)

    raw = score_margins(z)
    routed = evaluate(raw)
    distances = evaluate(clearance(z, panel.step[::-1]))
    point_i, point_d, point = measure(raw, *areas)
    route_i, route_d, route = measure(routed, *areas)
    radius = measure(distances, *areas)[2]
    attacked = evaluate(raw > 0.0)
    test = measure(attacked, *areas)[2]
    if not np.all((route > 0) == (test > 0)) or not np.all((route > 0) == (radius > 0)):
        raise ArithmeticError("Disagreement on the sign of a support measure")
    labels, step, lock = contest(layout, panel, fields)
    untraced = project(layout, labels, step, lock)
    board, _ = roundtrip(untraced)
    preserved, shares, own, after, sound = vector(board)
    windows, total = masks(board)
    wall = sh.distance(windows, layout.domain.exterior)
    result = []
    for k, i in enumerate(owner):
        d = shares[k].argmax()
        peak = shares[k, d]
        result.append(
            dict(
                window=k,
                source=i,
                recipient=d,
                pitch=panel.pitch,
                width_px=(2 * guard if disk else 6 if large else 4),
                wall_mm=wall[k],
                clipped=windows[k].area / total[k],
                area_mm2=total[k],
                radius_mm=layout.openings[k].radius,
                mark_weight=weights[k].sum(),
                raw_ink=int(point_i[i] > 0),
                raw_donor=int(point_d[k] > 0),
                raw=int(point[k] > 0),
                routed_ink=int(route_i[i] > 0),
                routed_donor=int(route_d[k] > 0),
                routed=int(route[k] > 0),
                slack=max(0.0, route[k] / 2.0),
                location_mm=max(0.0, radius[k]),
                ink=preserved[i],
                share=peak,
                after=after[k].max(),
                returned=own[k],
                width_i=int(sound[i]),
                width_j=int(sound[d]),
                success=int(peak >= 0.75 and preserved[i] >= 0.90 and sound[i] and sound[d]),
                inset_success=int(
                    after[k, d] >= 0.75 and preserved[i] >= 0.90 and sound[i] and sound[d]
                ),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/packs"))
    parser.add_argument("--split", default="valid-3")
    parser.add_argument("--model", nargs="+", default=["default="])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--disk", type=float)
    parser.add_argument("--extra", type=float, default=0.28)
    parser.add_argument("--tip", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rules = {s.split("=", 1)[0]: Field(s.split("=", 1)[1] or None) for s in args.model}
    files = sorted((args.root / args.split).glob("*.npz"))[: args.limit]
    if not files:
        parser.error("No layouts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f, threadpool_limits(1):
        schema = """split seed model error window source recipient pitch width_px wall_mm
                    clipped area_mm2 radius_mm mark_weight raw_ink raw_donor raw routed_ink
                    routed_donor routed slack location_mm ink share after returned width_i
                    width_j success inset_success""".split()
        writer = csv.DictWriter(f, fieldnames=schema, lineterminator="\n")
        writer.writeheader()
        for b, path in enumerate(files):
            layout = read_layout(path)
            obs = marks(layout, Atlas(layout).shape[0])
            for name, m in rules.items():
                try:
                    rows = diagnostics(layout, m, obs, args.disk, args.extra, args.tip)
                except (ValueError, sh.errors.GEOSException) as e:
                    # Do not silently drop any opening on an export failure.
                    print("failure", name, path.stem, str(e), flush=True)
                    rows = [
                        dict(window=k, source=o.owner, success=0, inset_success=0, error=str(e))
                        for k, o in enumerate(layout.openings)
                    ]
                for d in rows:
                    r = dict(split=args.split, seed=int(path.stem), model=name, error="") | d
                    writer.writerow(r)
            if (b + 1) % 8 == 0:
                print(b + 1, len(files), flush=True)
            f.flush()


if __name__ == "__main__":
    main()
