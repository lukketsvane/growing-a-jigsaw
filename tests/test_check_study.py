"""The recorded panel must include every scheduled outcome and timing."""

import csv
import json

import pytest

from scripts.check_study import (
    check,
    check_rows,
    check_timings,
    check_windows,
    records,
)
from scripts.estimates import index, lines
from scripts.speed import METHODS, summarize
from scripts.study import STUDY, sha


@pytest.fixture(scope="module")
def observed():
    return index(lines(STUDY / "sheets.jsonl"))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_audit_panel(observed):
    manifest = list(lines(STUDY / "inputs.jsonl"))
    cfg = (STUDY / "models.json").read_bytes()

    def audit(rows):
        return check_rows(json.loads(cfg), sha(cfg), manifest, rows)

    assert len(observed) == 4896 and len(manifest) == 252
    assert audit(observed) == 1116
    failed = [k for k, r in observed.items() if r.get("error")]
    assert len(failed) == 2 and all(k[2] == "phase" for k in failed)
    with pytest.raises(ValueError, match="Missing"):
        audit({k: r for k, r in observed.items() if k != failed[0]})
    with pytest.raises(ValueError, match="Unscheduled"):
        audit({**observed, ("extra", 1, "other", "grown"): {}})
    k = ("fixed9", 720000, "path-1441", "grown")
    with pytest.raises(ValueError, match="layouts"):
        audit({**observed, k: dict(observed[k], layout="another")})


def test_check_plan_before_use(tmp_path):
    (tmp_path / "models.json").write_text("{}")
    (tmp_path / "analysis.json").write_text("{}")
    with pytest.raises(ValueError, match="protocol"):
        check(tmp_path)


def test_openings(observed, tmp_path):
    src = STUDY / "windows.csv"
    assert check_windows(observed, src) == {
        "point-1441": [3567, 1705, 2021],
        "path-1441": [3371, 2593, 2366],
    }
    one = next(records(src))
    key = ("fixed9", int(one["seed"]), "point-1441", "grown")
    one_board = {key: {"robust": int(one["success"]), "gaps": 1}}
    dst = tmp_path / "audit.csv"
    with pytest.raises(ValueError, match="Nonbinary"):
        check_windows(one_board, write(dst, [dict(one, success=9)]))
    with pytest.raises(ValueError, match="Unexpected window"):
        check_windows(one_board, write(dst, [one, one]))
    with pytest.raises(ValueError, match="disagrees"):
        check_windows(one_board, write(dst, [dict(one, window=2)]))


def test_timings(observed, tmp_path):
    src = STUDY / "timing.csv"
    stats = check_timings(observed, src)
    assert (stats["sheets"], stats["repeats"]) == (24, 3)
    assert stats["median_ratio"][1] == pytest.approx(25.813813)
    rows = list(records(src))
    dst = tmp_path / "panel.csv"
    with pytest.raises(ValueError, match="Incomplete"):
        check_timings(observed, write(dst, rows[1:]))
    for key, value in (("layout", "x"), ("robust", "0"), ("order", 1)):
        with pytest.raises(ValueError):
            check_timings(
                observed, write(dst, [dict(rows[0], **{key: value})] + rows[1:])
            )
    with pytest.raises(ValueError, match="Different cuts"):
        summarize([dict(rows[0], svg="x")] + rows[1:])
    with pytest.raises(ValueError, match="Unbalanced"):
        summarize(rows[1:])
    with pytest.raises(ValueError, match="Invalid"):
        summarize([dict(rows[0], wall_s="nan")] + rows[1:])


def test_median_of_paired_ratios():
    rows = [
        dict(seed=s, method=m, cpu_s=t, wall_s=t, rep=k, svg=f"{s}-{m}")
        for s, pair in enumerate([(1, 2), (2, 20), (10, 10)])
        for m, t in zip(METHODS, pair)
        for k in range(3)
    ]
    assert summarize(rows)["median_ratio"] == [2.0, 2.0]
