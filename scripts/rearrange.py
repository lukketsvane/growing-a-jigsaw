"""Audit one cut inventory against several placements and an independent path count."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely as sh

from scripts.farlei import bundle, plate
from scripts.gallery import IDS
from scripts.passage import accepted, check, credits, group_drawing, plain
from scripts.ways import PORTS, layout
from seams.board import audit
from seams.drawing import export_svg, readback
from seams.itinerary import arrangements, cycles, seam_error, trace
from seams.modules import Rosette, assemble, rotation


def inspect(board):
    """Treat windows as labelled waste during the cut graph readback."""
    h = list(board.domain.interiors)
    if not h:
        svg = export_svg(board)
        info, v, _ = readback(svg, len(board.faces), board.faces)
    else:
        allparts = np.r_[board.faces, np.array([sh.Polygon(r) for r in h], object)]
        paper = plain(allparts)
        svg = export_svg(paper)
        info, v, _ = readback(svg, len(allparts), allparts)
        v = v[: len(board.faces)]
        info["pieces"] = len(v)
    # The source template has irrational coordinates. The SVG is a
    # seven-decimal projection, so compare like with like at the perimeter.
    frame = sh.transform(board.domain, lambda a: a.round(7))
    audit(v, frame)
    if sh.hausdorff_distance(v, board.faces).max() > 1e-7:
        raise ValueError("A face moved further than the export rounding bound")
    if frame.symmetric_difference(board.domain).area > 1e-7 * frame.length:
        raise ValueError("Unexplained material change")
    return info, v


def discrepancy(v, canonical, group, centers, turns):
    worst = 0.0
    for i, origin in enumerate(centers):
        xy = v[group == i]
        inverse = sh.transform(xy, lambda a: (a - origin) @ rotation(-turns[i]))
        worst = max(worst, float(sh.hausdorff_distance(inverse, canonical[i]).max()))
    return worst


def generate(folder, dest, plans, check_tiles=False, has_cache=False):
    dest.mkdir(parents=True, exist_ok=True)
    t = Rosette()
    n = max(len(layout(w).cells) for w in plans)
    tiles, arcs = bundle(folder, n, t, quick=has_cache)
    credit = credits(IDS, "Farlei")
    (dest / "CREDITS.txt").write_text(credit + "\n", encoding="utf-8")
    print("Ready", n, flush=True)
    if check_tiles:
        tiles_out = []
        for i, b in enumerate(tiles):
            _, v = inspect(b)
            diag = check(v)
            if not accepted(diag, len(v)):
                raise ValueError(f"Check section {i}")
            tiles_out.append(diag)
        (dest / "sections.json").write_text(json.dumps(tiles_out, indent=2), encoding="utf-8")
    canonical = {}
    for count, key in ((7, "rose"), (19, "field")):
        if n < count:
            continue
        master = layout(key)
        b, g, xy = assemble(t, tiles[:count], master.cells, master.turns)
        file = dest / f"cut-{len(b.faces)}.svg"
        cuts, v = group_drawing(b.faces, "Farlei / " + key, credit, file)
        blocks = [sh.transform(v[g == i], lambda a: a - c) for i, c in enumerate(xy)]
        if any(master.turns):
            raise ValueError("Canonical cut directions changed")
        if count == 19:
            for i in range(7):
                if sh.hausdorff_distance(blocks[i], canonical[7][0][i]).max() > 4.0e-6:
                    raise ValueError("The original 100 pieces have changed")
        canonical[count] = blocks, cuts
        skin = plate(t, tiles, arcs, key, "night", "print", 0.0, False)
        (dest / f"print-{len(b.faces)}.svg").write_text(skin, encoding="utf-8")
    if n == 19:
        b, g, xy = assemble(
            t, tiles[7:], [(i, j - (i // 2)) for i in range(4) for j in range(3)], [0] * 12
        )
        spec, extra = group_drawing(b.faces, "Farlei / extension", credit, dest / "cut-214.svg")
        skin = plate(t, tiles[7:], arcs[7:], "extension", "night", "print", 0.0, False)
        (dest / "print-214.svg").write_text(skin, encoding="utf-8")
        err = discrepancy(extra, canonical[19][0][7:], g, xy, [0] * 12)
        if err > 4.0e-6:
            raise ValueError("Extension changed")
        (dest / "extension.json").write_text(
            json.dumps(dict(svg=spec, error=err), indent=2), encoding="utf-8"
        )
    for which in plans:
        p = layout(which)
        k = len(p.cells)
        ports = PORTS[:k]
        graph, tips = trace(ports, p)
        dx, ang = seam_error(arcs, p, t.r)
        if dx > 1e-5 or ang > 1e-3:
            raise ValueError("Ink disconnect")
        b, g, xy = assemble(t, tiles[:k], p.cells, p.turns, openwork=True)
        cuts, v = inspect(b)
        err = discrepancy(v, canonical[k][0], g, xy, p.turns)
        if err > 4.0e-6:
            raise ValueError("Check rotation error")
        nc = len(list(cycles(p.cells, ports)))
        print(which, len(v), cuts, nc, err, flush=True)
        report = check(v)
        payload = dict(
            layout=which,
            cells=p.cells,
            sixth_turns=p.turns,
            order=p.order,
            ends=tips,
            ink_alignment_mm=dx,
            ink_angle_deg=ang,
            holes=len(b.domain.interiors),
            contours=cuts,
            cut_file=canonical[k][1],
            closed_cycles=nc,
            labelled_closed_assignments=arrangements(ports, nc),
            max_hausdorff_mm=err,
            checks=report,
            pass_all=accepted(report, len(v)),
        )
        (dest / f"{which}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if not payload["pass_all"]:
            print("REVIEW", which, flush=True)
        drawing = plate(t, tiles, arcs, which)
        (dest / f"{which}-key.svg").write_text(drawing, encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--plans", nargs="+", default=["rose", "tide", "field", "wing", "ship", "eye", "twins"]
    )
    p.add_argument("--sections", action="store_true")
    p.add_argument("--cache", action="store_true")
    a = p.parse_args()
    generate(a.folder, a.dest, a.plans, a.sections, a.cache)


if __name__ == "__main__":
    main()
