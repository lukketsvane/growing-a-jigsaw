"""Export linked, measured details of Figure 8 for the paper page."""

import json

from scripts.estimates import index, lines
from scripts.grow import openings, overlay
from scripts.hundred import SEED
from scripts.reproduce import compare, measure, replay
from scripts.study import ROOT, STUDY
from seams.board import masks
from seams.drawing import path

TARGET = ROOT / "docs" / "assets" / "hundred"


def checked(method):
    original, board, stats, _, changes = replay(SEED, method)
    if changes:
        raise ValueError(f"Different outcome {changes}")
    return original, board, stats


def pair(label, a, b, goal):
    cases = []
    values = []
    for name, board, stats in (a, b):
        checks = list(openings(board))
        count = sum(c["passed"] for c in checks)
        if count != stats["robust"] or len(checks) != 240 or stats["width"] != 100:
            raise ValueError("Unexpected measurement")
        cases.append(checks)
        values.append(count)
        (TARGET / (name + ".svg")).write_bytes(
            overlay(board, checks, mark=False).encode()
        )
    if tuple(values) != goal:
        raise ValueError(f"Unexpected result {values}")
    shapes, _ = masks(a[1])
    other, _ = masks(b[1])
    rows = []
    for x, y, w, v in zip(*cases, shapes, other, strict=True):
        if not w.equals_exact(v, 1e-7) or x["owner"] != y["owner"]:
            raise ValueError("Windows moved within a comparison")

        def data(c):
            return [round(c["share"], 6), round(c["retained"], 6), int(c["passed"])]

        rows.append(
            dict(
                x=round(w.centroid.x, 4),
                y=round(w.centroid.y, 4),
                d=path(w.exterior.coords, True, 4),
                a=data(x),
                b=data(y),
            )
        )
    payload = json.dumps(
        dict(names=[a[0], b[0]], counts=values, rows=rows),
        separators=(",", ":"),
        allow_nan=False,
    )
    (TARGET / (label + ".json")).write_bytes((payload + "\n").encode())
    flips = [(k + 1, r) for k, r in enumerate(rows) if r["a"][2] != r["b"][2]]
    print(
        label, values, len(flips), "changes", sum(r["b"][2] for i, r in flips), "gains"
    )
    print(
        "Largest change in share",
        sorted(
            [(round(r["b"][0] - r["a"][0], 3), k, r["x"], r["y"]) for k, r in flips],
            reverse=True,
        )[:6],
    )


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    base, grown, before = checked("both")
    fixed, after, _ = measure(base, True)
    result = index(lines(STUDY / "sheets.jsonl"))[("mix100", SEED, "both", "corrected")]
    if compare(result, after):
        raise ValueError("Edited example differs")
    pair("edits", ("grown", grown, before), ("edited", fixed, after), (204, 227))
    _, raw, first = checked("point-1441")
    _, connected, second = checked("path-1441")
    pair("loss", ("point", raw, first), ("path", connected, second), (149, 185))


if __name__ == "__main__":
    main()
