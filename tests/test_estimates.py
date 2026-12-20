"""One sheet means one observation, including after a failed export."""

import numpy as np
import pytest

from scripts.estimates import compute, describe, index, interval, paired, panel


def sample():
    cases = [dict(group="A", seed=i, n=9, gaps=g) for i, g in enumerate((2, 100, 0))]
    rows = []
    for case in cases:
        for fit in ("x1", "x2", "y"):
            i = case["seed"]
            gaps = case["gaps"]
            hits = gaps if fit == "x1" and i == 0 else gaps // 2 if fit in ("x1", "y") else 0
            r = dict(split="A", seed=i, trial=fit, n=9, gaps=gaps, style="grown")
            if fit == "x2" and i == 1:
                r["error"] = "Invalid export"
            else:
                r.update(
                    robust=hits,
                    single=gaps,
                    intact=gaps,
                    preserved=9,
                    pieces=9,
                    width=8 if i == 2 else 9,
                    iou=0.5,
                    recall=0.85,
                    coverage=0.57,
                )
            rows.append(r)
    return rows, cases


def test_average_fits_before_sampling_keep_failed_and_blank_boards():
    data, cases = sample()
    rows = index(data)
    x, e = panel(rows, cases, "A", ["x1", "x2"])
    y, f = panel(rows, cases, "A", ["y"])
    assert np.array_equal(e, [True, True, False]) and np.array_equal(e, f)
    out = describe(x, e, "x", ["x1", "x2"])
    assert out["rate"] == pytest.approx(0.375)
    assert out["all_width"] == pytest.approx(0.5)
    assert out["failures"] == 1 and out["exported"] == pytest.approx(5 / 6)
    assert out["width"] == pytest.approx((9 + 4.5 + 8) / 27)
    assert out["occupancy"] == pytest.approx(0.75)
    d = paired(x, y, e)
    assert d == dict(
        mean=-0.125, low=-0.25, high=0.0, level=0.975, sheets=2, wins=0, ties=1, losses=1
    )
    plan = [
        dict(
            name="example",
            group="A",
            methods=dict(net=["x1", "x2"], geom=["y"]),
            differences=[["net", "geom", 0.975]],
        )
    ]
    a, b = compute(rows, cases, plan)
    assert len(a) == 4 and b[0]["mean"] == d["mean"]


def test_duplicate_missing_or_changed_denominators_are_errors():
    data, cases = sample()
    with pytest.raises(ValueError, match="Duplicated"):
        index(data + [data[0]])
    with pytest.raises(ValueError, match="No measurement"):
        panel(index(data[1:]), cases, "A", ["x1"])
    data[0]["gaps"] += 1
    with pytest.raises(ValueError, match="changed the task"):
        panel(index(data), cases, "A", ["x1"])


def test_paired_bootstrap_matches_single_vectorised_draw():
    x = np.arange(13, dtype=float) ** 1.5
    draws = 1235
    old = np.random.default_rng(314159).choice(x, size=(draws, len(x))).mean(1)
    out = interval(x, draws=draws)
    np.testing.assert_allclose([out["low"], out["high"]], np.quantile(old, [0.025, 0.975]))
    with pytest.raises(ValueError):
        interval([np.nan])
