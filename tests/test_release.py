import numpy as np
import pytest
import shapely as sh

from scripts.inspection import inspect, roundtrip
from seams.competition import project
from seams.pack import Layout
from seams.release import open_rings, supported
from seams.trace import trace


def ring():
    y = np.zeros((80, 120), np.int32)
    y[:, 82:] = 1
    y[10:60, 25:72] = 2
    return y


def test_open_a_single_ring_and_multiple_nested_rings():
    for k in (3, 4):
        labels = ring()
        if k == 4:
            labels[32:53, 39:64] = 3
        with pytest.raises(ValueError, match="multiple rings"):
            trace(labels, k, np.ones(2))
        result = open_rings(labels, k, 3.0)
        faces, domain = trace(result, k, np.ones(2))
        assert not np.array_equal(result, labels)
        assert sh.is_valid(faces).all()
        assert sum(len(f.interiors) for f in faces) == 0
        assert np.isclose(sh.area(faces).sum(), domain.area)
        assert np.array_equal(result, open_rings(result, k, 3.0))


def test_disabled_and_protected_do_not_silently_change_a_ring():
    labels = ring()
    locked = np.full_like(labels, -1)
    targets = np.array([sh.box(1, 1, 16, 19), sh.box(91, 16, 103, 50), sh.box(31, 13, 66, 50)])
    region = sh.box(0, 0, 120, 80)
    layout = Layout(targets, [], "abc", region, np.zeros((3, 2)), region.area, 0.26)
    for opts in (dict(anchors=(2,)), dict(release=False)):
        with pytest.raises(ValueError, match="multiple rings"):
            project(layout, labels, np.ones(2), locked, neck=0.0, **opts)
    board = project(layout, labels, np.ones(2), locked, neck=0.0)
    reloaded, stats = roundtrip(board)
    reloaded.audit()
    assert board.opened_ring
    assert stats["pieces"] == 3
    assert inspect(board, slides=False)["opened_ring"]


def test_tips_beyond_the_main_core_can_change_owner():
    y = np.zeros((40, 60), np.int32)
    y[:, 30:] = 1
    y[17:19, 30:48] = 0
    z = supported(y, 2, 4, 6)
    assert (z[:, :26] == 0).all() and (z[:, 37:] == 1).all()
    assert np.array_equal(y[:, :30], z[:, :30])
    assert y[17, 47] == 0
    with pytest.raises(ValueError):
        supported(y, 2, 4, 2)
