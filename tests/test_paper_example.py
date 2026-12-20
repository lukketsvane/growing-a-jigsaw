"""Cross-check the small demo and command against the independent study path."""

import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import pytest
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.grow import grow, overlay
from scripts.reproduce import replay
from scripts.study import ROOT, STUDY, sha
from scripts.study_cases import job
from seams.drawing import readback
from seams.paper import WEIGHTS, PaperModel
from seams.shapes import template

WEIGHT_DIR = ROOT / "weights" / "study"


def test_same_three_models_and_same_svg():
    reference, _, stats, svg, changes = replay(720008, "both")
    assert not changes and len(reference.faces) == 9
    cv2.setNumThreads(1)
    args = job("fixed9", 720008)
    with threadpool_limits(1):
        m = PaperModel(WEIGHT_DIR)
        demo = m(*args)
        assert demo.svg == svg
        assert demo.measurements["robust"] == stats["robust"]
        b, measurements, shape, checks = grow(*args)
        assert shape == svg
        assert measurements["robust"] == stats["robust"]
        assert sum(c["passed"] for c in checks) == stats["robust"]
        assert ET.fromstring(overlay(b, checks)).tag.endswith("svg")


def test_plain_shape_with_no_gap():
    shapes = [template(sh.box(0, 0, 1, 1), "square")]
    m = PaperModel(WEIGHT_DIR)
    args = (shapes, sh.box(0, 0, 100, 100), 4, 8, True)
    with threadpool_limits(1):
        demo = m(*args)
        b, _, svg, checks = grow(*args)
        assert demo.svg == svg and not checks
        assert demo.measurements["gaps"] == demo.measurements["robust"] == 0
        assert ET.fromstring(overlay(b, checks)).tag.endswith("svg")


def test_embedded_weights_and_checksums(tmp_path):
    cfg = json.loads((STUDY / "models.json").read_bytes())
    with ZipFile(ROOT / "docs/assets/engine.zip") as bundle:
        for name, value in WEIGHTS.items():
            raw = bundle.read("weights/study/" + name)
            assert sha(raw) == value == cfg["weights"][name]
        assert bundle.read("seams/paper.py") == (ROOT / "seams/paper.py").read_bytes()
    (tmp_path / next(iter(WEIGHTS))).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Different weights"):
        PaperModel(tmp_path)


def test_instant_examples():
    for name in ("figure", "boat", "animal"):
        for seed in (9, 37):
            cache = ROOT / f"docs/assets/{name}-paper-{seed}.json"
            d = json.loads(cache.read_bytes())
            assert d["measurements"]["pattern"] == "paper"
            assert readback(d["svg"], 36)["pieces"] == 36
            assert len(d["preview"]["tiles"]) == 36


def test_window_counts_and_synchronized_insets():
    for pair, scores, changed, gains in (
        ("edits", [204, 227], 23, 23),
        ("loss", [149, 185], 52, 44),
    ):
        values = json.loads((ROOT / f"docs/assets/hundred/{pair}.json").read_bytes())
        cells = values["rows"]
        assert len(cells) == 240
        for r in cells:
            assert 0 < r["x"] < 304.8 and 0 < r["y"] < 304.8
            for key in ("a", "b"):
                share, ink, hit = r[key]
                assert hit == int(share >= 0.75 and ink >= 0.90)
        assert [sum(c[k][2] for c in cells) for k in ("a", "b")] == scores
        assert sum(c["a"][2] != c["b"][2] for c in cells) == changed
        assert sum(c["a"][2] < c["b"][2] for c in cells) == gains
