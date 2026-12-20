"""Only input geometry may determine eligibility for the reported estimand."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scripts.study_cases import SETS, cases, coast, record
from scripts.synthetic import BASE, LIBRARY

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    rows = (ROOT / "results/study/inputs.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(r) for r in rows]


def test_input_manifest_is_complete():
    manifest = inputs()
    assert [(r["group"], r["seed"]) for r in manifest] == list(cases())
    assert len({r["seed"] for r in manifest}) == len(manifest) == 252
    assert sum(r["n"] for r in manifest) == 7312
    assert sum(r["gaps"] for r in manifest) == 21471
    assert {r["seed"] for r in manifest if not r["gaps"]} == {
        720119,
        722020,
        723017,
        723034,
        723035,
        723036,
        723039,
    }
    for r in manifest:
        assert len(r["ids"]) == len(set(r["ids"])) == len(r["counts"]) == len(r["probes"])
        assert sum(r["counts"]) == r["n"]
        assert np.dot(r["counts"], r["probes"]) == r["gaps"]


def test_separated_libraries_and_balanced_transfer():
    seeds = [set(range(seed, seed + n)) for seed, n in LIBRARY.values()]
    assert len(set.union(*seeds)) == sum(map(len, seeds))
    assert BASE["holdout"] == SETS["fixed9"][0]
    assert {s for _, s in cases()}.isdisjoint({BASE["valid"], BASE["train"]})
    roles = json.loads((ROOT / "data/rock/roles.json").read_text())
    assert not set(roles["transfer"]).intersection(roles["gallery"])
    manifest = inputs()
    one = [r["ids"][0] for r in manifest if r["group"] == "one9"]
    assert sorted(one) == sorted(roles["transfer"])
    mix = [r for r in manifest if r["group"] == "mix100"]
    for fixed in (True, False):
        seen = Counter(i for r in mix if r["upright"] is fixed for i in r["ids"])
        assert seen == Counter({i: 2 for i in one})
    assert len({tuple(sorted(r["ids"])) for r in mix}) == len(mix)


def test_coasts_are_simple_and_have_equal_area():
    for _, seed in cases(["coast36"]):
        p = coast(seed)
        assert p.is_valid and not p.interiors
        assert p.area == pytest.approx(177.8**2)
        assert p.convex_hull.area > p.area


def test_manifest_matches_fresh_generation():
    # Coordinates may differ by float roundoff across platforms.
    for r in inputs():
        result = record(r["group"], r["seed"])
        for k in ("seed", "n", "upright", "ids", "counts", "probes", "gaps"):
            assert result[k] == r[k]
        assert result["pitch_mm"] == pytest.approx(r["pitch_mm"])
