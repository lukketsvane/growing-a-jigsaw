"""Exercise the study pipeline without scoring any held-out example."""

import hashlib
import io
import json

import pytest

from scripts.study import cases, evaluate, index, practice_rows, settings, verify


def fixture():
    return dict(
        placements=dict(base=dict(rule="default", weights=[])),
        methods=dict(
            closest=dict(placement="base", allocator="distance"),
            hint=dict(placement="base", allocator="protect/1.2/0.1/0.01/0.06"),
        ),
        blocks=[dict(sets=["fixed9"], methods=["closest", "hint"])],
        weights={},
    )


def test_shards_cover_inputs_and_reject_duplicate_requests():
    cfg = fixture()
    sample = [dict(group="fixed9", seed=i) for i in range(10)]

    def requests(k):
        return list(cases(cfg, sample, ["fixed9"], ["hint"], (k, 3), None))

    assert sorted(row["seed"] for k in range(3) for row, _, _ in requests(k)) == list(
        range(10)
    )
    with pytest.raises(ValueError, match="sharding"):
        requests(3)
    cfg["blocks"] *= 2
    with pytest.raises(ValueError, match="Duplicate scheduled"):
        requests(0)


def test_wrong_weights_cannot_be_scored(tmp_path):
    p = tmp_path / "test.npz"
    p.write_bytes(b"fixture")
    checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()}
    assert verify(tmp_path, p.name, checks) == str(p)
    p.write_bytes(b"drift")
    with pytest.raises(ValueError, match="changed"):
        verify(tmp_path, p.name, checks)
    with pytest.raises(ValueError, match="Unregistered"):
        verify(tmp_path, "../test.npz", checks)


def test_rehearsal_resumes_without_replaying_geometry_and_detects_damage(tmp_path):
    cfg = fixture()
    data = practice_rows(1)
    methods = {"closest", "hint"}
    controls, rules = settings(cfg, tmp_path, methods)
    requests = list(cases(cfg, data, ["fixed9"], sorted(methods), (0, 1), None))

    def run(done):
        stream = io.StringIO()
        evaluate(
            requests,
            controls,
            rules,
            tmp_path,
            stream,
            done,
            "unit-test",
            True,
            "cpu",
            88,
        )
        return [json.loads(r) for r in stream.getvalue().splitlines()]

    first = run(set())
    assert len(first) == 2 and len({r["layout"] for r in first}) == 1
    assert {r["trial"] for r in first} == methods
    assert all(r["pieces"] == 9 and "error" not in r for r in first)
    assert run(set(index(first))) == []
    last = run(set(index(first[:1])))
    assert len(last) == 1 and last[0]["layout"] == first[0]["layout"]
    receipt = tmp_path / "base" / "fixed9" / "820000.json"
    d = json.loads(receipt.read_text())
    d["layout"] = "disagrees"
    receipt.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="Changed cached geometry"):
        run(set())


def test_validate_actual_placement_dependencies_before_loading(tmp_path):
    cfg = fixture()
    base = cfg["placements"]["base"]
    base["rule"] = "value/first/.2/.5/0/0+energy/.05/.5/.25/0/34"
    with pytest.raises(ValueError, match="site-first-1441"):
        settings(cfg, tmp_path, {"hint"})
    base["rule"] = "clear+energy/.05/.5/.25/0/34"
    with pytest.raises(ValueError, match="site-energy-1441"):
        settings(cfg, tmp_path, {"hint"})
    base["rule"] = "clear"
    base["weights"] = ["stray.npz"]
    with pytest.raises(ValueError, match="Declared placement files"):
        settings(cfg, tmp_path, {"hint"})
    base["weights"] = []
    cfg["methods"]["hint"]["allocator"] = "mistyped"
    with pytest.raises(ValueError, match="Unknown control"):
        settings(cfg, tmp_path, {"hint"})
