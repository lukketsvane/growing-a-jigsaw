"""Exercise the quick start and both 100-piece vector examples."""

import json

import pytest

from scripts.estimates import index, lines
from scripts.hundred import SEED, credits
from scripts.reproduce import compare, replay, write
from scripts.study import ROOT, STUDY, sha
from seams.drawing import readback


def test_replay_small_sheet(tmp_path):
    _, _, stats, svg, changes = replay(720000, "path-1441")
    assert not changes
    assert (stats["pieces"], stats["gaps"]) == (9, 54)
    assert readback(svg, 9)["seams"] == stats["seams"]
    assert compare(stats, dict(stats, iou=stats["iou"] + 1e-8)) == {}
    changed = dict(stats, iou=stats["iou"] + 0.01, robust=stats["robust"] - 1)
    assert set(compare(stats, changed)) == {"robust", "iou"}
    folder = tmp_path / "given"
    write(folder, stats, svg, changes)
    assert sha((folder / "pattern.svg").read_bytes()) == stats["svg_sha256"]
    with pytest.raises(FileExistsError):
        write(folder, stats, svg, changes)


def test_refuse_unknown_inputs():
    with pytest.raises(ValueError, match="No unique"):
        replay(1)
    with pytest.raises(ValueError, match="No record"):
        replay(720000, "unlisted")


def test_published_vector_examples():
    folder = ROOT / "examples" / "hundred"
    assert (folder / "CREDITS.txt").read_text(encoding="utf-8") == credits()
    rows = index(lines(STUDY / "sheets.jsonl"))
    for style, count in (("grown", 204), ("corrected", 227)):
        report = json.loads((folder / style / "report.json").read_bytes())
        stats = report["measurements"]
        assert not report["differences"]
        row = rows["mix100", SEED, "both", style]
        assert not compare(row, stats)
        assert row["layout"] == stats["layout"]
        assert (stats["robust"], stats["gaps"], stats["width"]) == (count, 240, 100)
        raw = (folder / style / "pattern.svg").read_bytes()
        assert sha(raw) == stats["svg_sha256"]
        audit = readback(raw.decode("utf-8"), 100)
        for key in ("pieces", "seams", "line_mm", "width_mm", "height_mm"):
            assert audit[key] == pytest.approx(stats[key], abs=1e-7)
        assert audit["width_mm"] == audit["height_mm"] == 304.8


def test_supplemental_checks(tmp_path):
    from scripts.check_study import check_refit, check_tips

    papers = list(lines(STUDY / "inputs.jsonl"))
    rep = check_refit(STUDY / "refit.jsonl", papers)
    assert (rep["wins"], rep["ties"], rep["losses"]) == (105, 7, 7)
    assert rep["mean"] == pytest.approx(0.095693988)
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete"):
        check_refit(empty, papers)
    results = index(lines(STUDY / "sheets.jsonl"))
    source = STUDY / "width.csv"
    n, area = check_tips(results, source)
    assert n == 6 and area == pytest.approx(0.29203672)
    copy = tmp_path / "double.csv"
    rows = source.read_text().splitlines()
    copy.write_text("\n".join(rows + rows[-1:]))
    with pytest.raises(ValueError, match="Unexpected"):
        check_tips(results, copy)
