"""An assignment must preserve the artist's list, even when motifs repeat."""

from itertools import permutations, product

import numpy as np
import pytest
import shapely as sh

from seams.orient import rule
from seams.pack import pack
from seams.shapes import template
from seams.siting import Value, neighbourhood, proposal


def inputs():
    u = template(sh.Polygon([(0, 0), (0, 3), (1, 3), (1, 1), (2, 1), (2, 3), (3, 3), (3, 0)]), "U")
    v = template(sh.box(0, 0, 2, 1), "L")
    assert u.slots and not v.slots
    return [u, v, u], sh.box(0, 0, 2.7, 1.6), np.array([[0.33, 0.71], [1.32, 0.94], [2.2, 0.47]])


def linear(tmp_path, turns=4, maxjobs=1):
    f = tmp_path / "toy.npz"
    rng = np.random.default_rng(42)
    np.savez(
        f,
        mean=np.zeros(36),
        std=np.ones(36),
        layers=1,
        w0=rng.normal(size=(4, 36)) * 0.1,
        b0=np.zeros(4),
    )
    return Value(f, turns=turns, maxjobs=maxjobs)


def test_features_match_one_action_and_are_translation_invariant():
    jobs, rect, centres = inputs()
    rot = np.arange(6) * 0.52
    near = neighbourhood(centres)
    for job in jobs:
        x, h = proposal(job, rect.bounds, centres, near, np.arange(3), rot, 30)
        y, u = proposal(
            job,
            np.array(rect.bounds) + [4, -2, 4, -2],
            centres + [4, -2],
            near,
            np.array([1]),
            rot[3:4],
            30,
        )
        assert np.isfinite(x).all()
        assert x.shape == (3, 6, max(1, len(job.slots)), 36)
        np.testing.assert_allclose(x[1, 3], y[0, 0], atol=1e-6)
        np.testing.assert_allclose(h[1, 3], u[0, 0], atol=1e-6)


def test_joint_assignment_and_angles_equal_exhaustive_search(tmp_path):
    jobs, rect, centres = inputs()
    theta = np.array([0.78, 0.44, 0.75])
    value = linear(tmp_path)
    order, angles = value(jobs, rect, centres, theta, False, 30)
    assert sorted(map(id, order)) == sorted(map(id, jobs))
    rot = theta[0] + np.arange(4) * np.pi / 2
    costs = []
    for job in jobs:
        x, h = proposal(job, rect.bounds, centres, neighbourhood(centres), np.arange(3), rot, 30)
        pred = value.predict(x)
        costs.append(
            (1.0 - pred[:, :, : len(job.slots), 0]).sum(2) + 0.2 * h - 0.5 * pred[..., 2].mean(2)
        )

    def score(p, a):
        return sum(costs[j][k, t] for k, (j, t) in enumerate(zip(p, a)))

    expected = min(score(p, a) for p in permutations(range(3)) for a in product(range(4), repeat=3))
    ix = [next(j for j, s in enumerate(jobs) if s is shape) for shape in order]
    chosen = [np.argmin(np.abs(rot - angle)) for angle in angles]
    assert score(ix, chosen) == pytest.approx(expected, abs=5e-7)
    other, angles2 = linear(tmp_path, maxjobs=4)(jobs, rect, centres, theta, False, 30)
    assert list(map(id, order)) == list(map(id, other))
    np.testing.assert_allclose(angles, angles2)


def test_structured_initialisation_is_optional_and_respects_upright(tmp_path):
    jobs, rect, centres = inputs()
    domain = sh.box(0, 0, 85, 85)
    baseline = pack(jobs[:2], domain, 6, 489, steps=19, upright=True)
    for value in (linear(tmp_path), rule("matching"), rule("next")):
        ordered, a = value(jobs, rect, centres, np.zeros(3), True, 29.0)
        assert sorted(map(id, ordered)) == sorted(map(id, jobs))
        assert np.all(a == 0.0)
        new = pack(jobs[:2], domain, 6, 489, upright=True, initial=value, steps=19)
        assert sorted(new.names) == sorted(baseline.names)
        assert len(new.openings) == len(baseline.openings)
        order, angles = value(jobs, sh.Point(1, 1).buffer(1), centres, np.zeros(3), True, 29.0)
        assert sorted(map(id, order)) == sorted(map(id, jobs))
        assert np.all(angles == 0.0)
