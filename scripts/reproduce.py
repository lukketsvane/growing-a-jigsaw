"""Rebuild one test sheet and verify the exported vector drawing against its record."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.bench import render
from scripts.check_study import MODELS
from scripts.estimates import index, lines
from scripts.inspection import inspect, roundtrip
from scripts.place_bench import generate
from scripts.study import ROOT, STUDY, layout_key, settings, sha
from scripts.study_cases import job
from seams.correction import improve
from seams.drawing import export_svg


def measure(board, corrected=False):
    """Keep the supplied board intact. Score the same coordinates we write."""
    faces, edits = improve(board) if corrected else (board.faces, {})
    report = inspect(board, faces, slides=False)
    read, _ = roundtrip(board, faces)
    return read, report | edits, export_svg(board, faces)


def compare(expected, stats):
    """Compare discrete endpoints exactly and floating point areas to tolerance."""
    changed = {}
    for key in (
        "gaps",
        "n",
        "pieces",
        "robust",
        "single",
        "intact",
        "width",
        "preserved",
    ):
        if stats[key] != expected[key]:
            changed[key] = (expected[key], stats[key])
    for key in ("iou", "recall", "area_error", "difference"):
        if not np.isclose(stats[key], expected[key], rtol=0, atol=1e-6):
            changed[key] = (expected[key], stats[key])
    return changed


def replay(seed=724004, method="both", corrected=False):
    """Return original board, measured board, summary, SVG and any discrepancies."""
    style = "corrected" if corrected else "grown"
    raw = (STUDY / "models.json").read_bytes()
    if sha(raw) != MODELS:
        raise ValueError("Frozen study changed")
    recipe = json.loads(raw)
    if sha((STUDY / "inputs.jsonl").read_bytes()) != recipe["inputs"]:
        raise ValueError("Changed inputs")
    tasks = [r for r in lines(STUDY / "inputs.jsonl") if r["seed"] == seed]
    if len(tasks) != 1:
        raise ValueError(f"No unique study row for seed {seed}")
    group = tasks[0]["group"]
    expected = index(lines(STUDY / "sheets.jsonl")).get((group, seed, method, style))
    if expected is None:
        raise ValueError(f"No record for {seed}, {method}, {style}")
    if expected.get("error"):
        raise ValueError(f"Original trial failed: {expected['error']}")
    if expected["study"] != MODELS:
        raise ValueError("Different scoring plan")
    cv2.setNumThreads(1)
    cfg, rules = settings(recipe, ROOT / "weights" / "study", {method})
    pose = recipe["methods"][method]["placement"]
    with threadpool_limits(1):
        placed = generate(*job(group, seed), recipe["steps"], cfg[pose])
        digest = layout_key(placed)
        board = render(placed, rules[method], seed, device="cpu")
        read, stats, svg = measure(board, corrected)
    diff = compare(expected, stats)
    if digest != expected["layout"]:
        diff["layout"] = (expected["layout"], digest)
    stats.update(
        seed=seed,
        group=group,
        method=method,
        style=style,
        layout=digest,
        svg_sha256=sha(svg.encode("utf-8")),
    )
    return board, read, stats, svg, diff


def write(folder, stats, svg, diff):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "pattern.svg").write_bytes(svg.encode("utf-8"))
    (folder / "report.json").write_text(
        json.dumps(
            {"measurements": stats, "differences": diff}, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=724004)
    parser.add_argument("--method", default="both", help="Trial name in sheets.jsonl")
    parser.add_argument(
        "--corrected", action="store_true", help="Apply the optional seam edits"
    )
    parser.add_argument("--out", type=Path, help="New directory for SVG and report")
    args = parser.parse_args()
    _, _, stats, svg, diff = replay(args.seed, args.method, args.corrected)
    folder = args.out or Path("work") / f"{args.seed}-{args.method}-{stats['style']}"
    write(folder, stats, svg, diff)
    print(folder / "pattern.svg")
    print(
        f"{stats['robust']} / {stats['gaps']} successful openings, "
        f"{stats['width']} / {stats['n']} pieces pass width"
    )
    if diff:
        raise SystemExit(f"Review differences in report.json: {list(diff)}")
    print("Layout, counts and areas agree with the recorded sheet.")


if __name__ == "__main__":
    main()
