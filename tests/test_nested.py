"""Small independent checks on the nested solver and its movement witnesses."""

import numpy as np
import pytest
import shapely as sh

from seams.board import Board, audit
from seams.drawing import export_svg, readback
from seams.fasten import close_contacts
from seams.metrics import width_mask
from seams.nesting import compose
from seams.pack import Layout
from seams.relax import relax
from seams.slide import assess
from seams.witness import components, lost, ranges


def four():
    p = np.asarray([sh.box(x, y, x + 24, y + 24) for y in (0, 24) for x in (0, 24)])
    return Board(p, p.copy(), [], "abcd", sh.box(0, 0, 48, 48))


def test_lock_same_two_curves():
    board = four()
    groups = [0, 0, 1, 1]
    result, details = close_contacts(board, groups, (), seed=77)
    assert details["joints"] == 2
    assert width_mask(result).all()
    assert assess(result[:2])[0.5]["all_groups"]
    assert assess(result[2:])[0.5]["all_groups"]
    assert not assess(result)[0.5]["all_groups"]
    for i in [0, 2]:
        assert sh.coverage_union_all(result[i : i + 2]).equals(
            sh.coverage_union_all(board.faces[i : i + 2])
        )
    readback(export_svg(board, result), 4)


def test_motion_checker_matches_event_sweep():
    board = four()
    for pins in [(), (0,), (1, 3)]:
        f = close_contacts(board, [0] * 4, pins, seed=69)[0]
        events = ranges(f, 0.25, 0.5)
        cmp = components(events, np.arange(4), True)
        assert bool(cmp) == (not assess(f)[0.5]["all_groups"])
        # Independently check every reported group against all directed contacts.
        for members, windows in cmp.items():
            for angle, width in windows:
                assert width > 0
                for (i, j), sectors in events.items():
                    if (i in members) == (j in members):
                        continue
                    phi = (angle + np.pi * (j in members)) % (2 * np.pi)
                    assert not any(a <= phi <= b for a, b in sectors)


def test_range_difference():
    old = np.array([[0.0, 2.0], [3.0, 5.0]])
    assert lost(old, np.array([[1.0, 4.0]])) == pytest.approx(2)
    assert lost(old, np.array([[0.0, 5.0]])) == pytest.approx(0)


def test_blended_contours_share_vertices():
    f, d = relax(four().faces, steps=2)
    audit(f, d)
    assert width_mask(f).all()


def test_single_lattice_supports_a_hole():
    d = sh.box(0.0, 0.0, 60.0, 60.0)
    hull = sh.box(19.0, 19.0, 41.0, 41.0)
    outer = d.difference(hull)
    p = np.array(
        [sh.box(x - 5, y - 5, x + 5, y + 5) for x, y in [(10, 12), (48, 12), (48, 49), (12, 49)]]
    )
    targets = np.array([sh.box(20.0, 20.0, 29.0, 39.0), sh.box(31.0, 20.0, 40.0, 39.0)])

    def layout(t, z):
        return Layout(t, [], "o" * len(t), z, sh.get_coordinates(sh.centroid(t)), z.area, 0.4)

    a, b = layout(p, outer), layout(targets, hull)
    result, g, _ = compose([a, b], "distance", [0, 0], resolution=2.65)
    assert list(g) == [0, 0, 0, 0, 1, 1]
    assert sh.coverage_union_all(result.faces[g == 1]).symmetric_difference(hull).area < 65.0
    assert result.audit()["count"] == 6
    readback(export_svg(result), 6)
    with pytest.raises(ValueError):
        compose([a, layout(p, d)], "distance", [0, 0])


def test_frozen_contact():
    r = four()
    f, _ = close_contacts(r, [0] * 4, (1,), seed=42)
    assert f[1].equals_exact(r.faces[1], 0.0)


def test_release_hashes_and_roundtrip():
    import hashlib
    import json
    from pathlib import Path
    from seams.drawing import readback

    folder = Path(__file__).resolve().parents[1] / "examples" / "innsegling"
    spec = json.loads((folder / "audit.json").read_text())
    for name, item in spec["drawings"].items():
        raw = (folder / (name + ".svg")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        result = readback(raw.decode("utf-8"), item["pieces"])
        assert abs(result["line_mm"] - item["line_mm"]) < 1e-6
