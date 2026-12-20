"""Run the paper's three frozen networks on new drawings, entirely on CPU."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.bench import render
from scripts.check_study import MODELS
from scripts.place_bench import generate
from scripts.reproduce import measure
from scripts.study import ROOT, STUDY, layout_key, settings, sha
from seams.board import masks
from seams.design import domain
from seams.drawing import number, path, preview
from seams.metrics import allocation, width_mask
from seams.shapes import read_shapes

METHODS = {
    "point": "point-1441",
    "path": "path-1441",
    "geometric": "shared",
    "learned": "both",
}


def openings(board):
    """Report each real window in input order. Indices in the report start at one."""
    areas = sh.area(sh.intersection(board.faces, board.targets))
    ink = areas / sh.area(board.targets)
    shares, _ = allocation(board)
    widths = width_mask(board.faces)
    windows, _ = masks(board)
    for k, opening in enumerate(board.openings):
        i = int(opening.owner)
        share = shares[k].copy()
        share[i] = -1
        j = int(share.argmax())
        filled = float(share[j])
        result = filled >= 0.75 and ink[i] >= 0.9 and widths[i] and widths[j]
        yield dict(
            window=k + 1,
            owner=i + 1,
            neighbour=(j + 1 if filled > 0 else None),
            share=filled,
            retained=float(ink[i]),
            passed=bool(result),
            bounds=list(windows[k].bounds) if not windows[k].is_empty else None,
        )


def regions(region):
    """Flatten intersections, which may contain points or disjoint fragments."""
    if region.is_empty:
        return
    if region.geom_type == "Polygon":
        yield region
    elif region.geom_type in ("MultiPolygon", "GeometryCollection"):
        for member in region.geoms:
            yield from regions(member)


def overlay(board, checks, *, mark=True):
    """Vector proof of retained ink, shared seams and failed openings."""
    data = preview(board, board.faces, places=5)
    box = " ".join(map(number, data["box"]))
    size = max(data["box"][2:])
    line = number(0.0013 * size)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">',
        "<title>Retained ink and missed openings</title>",
        "<desc>Navy marks retained ink. Red marks failed openings. Preview only.</desc>",
        f'<path d="{data["border"]}" fill="white"/>',
        '<g fill="#263854">',
    ]
    for region in sh.intersection(board.faces, board.targets):
        for fragment in regions(region):
            if (
                fragment.geom_type == "Polygon"
                and fragment.area > 1e-10 * board.domain.area
            ):
                parts.append(f'<path d="{path(fragment.exterior.coords, True, 6)}"/>')
    parts.extend(
        [
            "</g>",
            f'<g fill="none" stroke="#111214" stroke-width="{line}" stroke-linejoin="round" stroke-linecap="round">',
        ]
    )
    for d in data["seams"] + [data["border"]]:
        parts.append(f'<path d="{d}"/>')
    parts.extend(["</g>", f'<g fill="#fbe1da" stroke="#b34426" stroke-width="{line}">'])
    windows, _ = masks(board)
    for w, check in zip(windows, checks, strict=True):
        if mark and not check["passed"]:
            for fragment in regions(w):
                if fragment.area > 1e-10 * board.domain.area:
                    parts.append(
                        f'<path d="{path(fragment.exterior.coords, True, 6)}"/>'
                    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


def grow(
    shapes,
    region,
    count,
    seed,
    upright=False,
    method="learned",
    corrected=False,
    weights=ROOT / "weights" / "study",
):
    """Match the study recipe, including validation of all selected weights."""
    if count < max(2, len(shapes)):
        raise ValueError(f"Choose at least {max(2, len(shapes))} pieces")
    if seed < 0:
        raise ValueError("Choose a non-negative seed")
    if region.area <= 0 or np.prod(region.bounds[2:]) / region.area > 20:
        raise ValueError("Use a fuller board outline")
    raw = (STUDY / "models.json").read_bytes()
    if sha(raw) != MODELS:
        raise ValueError("The study recipe has changed")
    recipe = json.loads(raw)
    trial = METHODS[method]
    poses, rules = settings(recipe, Path(weights), {trial})
    cfg = recipe["methods"][trial]
    pose = cfg["placement"]
    with threadpool_limits(1):
        placed = generate(
            shapes, region, count, seed, upright, recipe["steps"], poses[pose]
        )
        base = render(placed, rules[trial], seed, device="cpu")
        board, stats, svg = measure(base, corrected)
        checks = list(openings(board))
    if (
        len(checks) != stats["gaps"]
        or sum(r["passed"] for r in checks) != stats["robust"]
    ):
        raise ValueError("Window results disagree with the vector measurements")
    stats.update(
        seed=seed,
        trial=trial,
        style="corrected" if corrected else "grown",
        layout=layout_key(placed),
        upright=upright,
        svg_sha256=sha(svg.encode()),
        weights=[cfg["allocator"], *recipe["placements"][pose]["weights"]],
    )
    return board, stats, svg, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", type=Path, nargs="+", help="Drawings or folders of drawings"
    )
    parser.add_argument("-n", "--count", type=int, default=36)
    parser.add_argument(
        "--width", type=float, default=304.8, help="Board width in millimetres"
    )
    parser.add_argument("--height", type=float)
    parser.add_argument("--outline", type=Path, help="Optional closed outer silhouette")
    parser.add_argument("--method", choices=METHODS, default="learned")
    parser.add_argument("--upright", action="store_true")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument(
        "--corrected", action="store_true", help="Apply guarded local edits"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "weights" / "study",
        help="Folder containing the unmodified study checkpoints",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new folder to keep the previous drawing")
    cv2.setNumThreads(1)
    try:
        shapes = read_shapes(args.paths)
        region = domain(args.width, args.height, args.outline)
        board, stats, svg, checks = grow(
            shapes,
            region,
            args.count,
            args.seed,
            args.upright,
            args.method,
            args.corrected,
            args.weights,
        )
        proof = overlay(board, checks)
        report = json.dumps(
            dict(measurements=stats, windows=checks), indent=2, allow_nan=False
        )
        args.out.mkdir(exist_ok=False, parents=True)
        for name, value in (
            ("pattern.svg", svg),
            ("preview.svg", proof),
            ("report.json", report + "\n"),
        ):
            (args.out / name).write_bytes(value.encode())
    except (OSError, ValueError, cv2.error, sh.errors.GEOSException) as e:
        parser.error(str(e))
    print(args.out / "preview.svg")
    print(f"{stats['pieces']} pieces, {stats['width']} pass the digital width check")
    if checks:
        print(f"{stats['robust']} of {len(checks)} openings pass all three tests")
    else:
        print("These drawings have no measurable openings.")


if __name__ == "__main__":
    main()
