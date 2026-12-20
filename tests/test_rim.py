"""Learned and geometric placement must accept the same board and actions."""

import numpy as np
import pytest
import shapely as sh
from scipy.optimize import approx_fprime

from seams.orient import rule
from seams.pack import _Boundary, pack
from seams.rim import Rim, second_wall
from tests.test_potential import model
from tests.test_siting import inputs, linear


def curved():
    return sh.box(0.0, 0.0, 3.2, 2.5).difference(sh.Point(2.4, 2.4).buffer(0.69))


def test_two_walls_need_distinct_directions_even_at_wraparound():
    # The nearest two occupied directions form a single side of the rim.
    maps = np.array([0.3, 0.8, 0.5, 0.9, 0.6, 0.7, 0.55, 0.31])[:, None]
    for k in range(8):
        assert second_wall(np.roll(maps, k, axis=0))[0] == pytest.approx(0.5)


def test_hole_and_curved_rim_and_signed_gradient():
    outline = curved().difference(sh.Point(0.9, 1.4).buffer(0.35))
    rim = Rim(_Boundary(outline, 7))
    points = np.array([[0.89, 1.4], [2.4, 2.2], [0.19, 0.25], [2.91, 0.31]])
    got = rim.distances(points)
    assert got[0, 0] < -0.3 and got[1, 0] < -0.4
    np.testing.assert_allclose(got[2], [0.19, 0.25], atol=0.022)
    rng = np.random.default_rng(16)
    pts = rng.uniform((-0.45, -0.3), (3.4, 2.6), size=(9, 2))
    w = rng.normal(size=(len(pts), 2))
    values, normal = rim.distances(pts, gradient=True)
    exact = (w[:, :, None] * normal).sum(1)
    np.testing.assert_allclose(values, rim.distances(pts))
    assert np.all(values[:, 0] <= values[:, 1])
    numeric = approx_fprime(
        pts.ravel(), lambda x: (rim.distances(x.reshape(pts.shape)) * w).sum(), 1.0e-7
    )
    np.testing.assert_allclose(exact.ravel(), numeric, atol=1e-5)


@pytest.mark.parametrize("upright", [True, False])
def test_separate_proposers_share_the_same_rotations(tmp_path, upright):
    jobs, _, centres = inputs()
    value = linear(tmp_path, turns=32)
    theta = np.zeros(3) if upright else np.array([0.41, -0.93, 1.71])
    for propose in (rule("shared"), value):
        out, direction = propose(jobs, curved(), centres, theta, upright, 30)
        assert sorted(map(id, out)) == sorted(map(id, jobs))
        offset = (direction - theta[0]) * (16 / np.pi)
        np.testing.assert_allclose(offset, np.rint(offset), atol=1e-12)
        if upright:
            np.testing.assert_array_equal(direction, np.zeros(3))


@pytest.mark.parametrize("channels", [41, 69])
def test_curved_board_reuses_the_trained_channels_with_finite_derivatives(
    tmp_path, channels
):
    jobs, _, _ = inputs()
    domain = sh.transform(curved(), lambda p: 32 * p + [4.23, -8.13])
    end = pack(
        jobs[:2],
        domain,
        6,
        293,
        upright=True,
        steps=23,
        initial=linear(tmp_path),
        refine=model(tmp_path, nf=channels),
    )
    assert sorted(end.types) == [0, 0, 0, 1, 1, 1]
    assert len(end.openings) == 3 * len(jobs[0].slots)
    assert np.isfinite(end.poses).all() and (end.poses[:, 2] == 0.0).all()
    assert 0.25 < end.coverage < 1.0
