"""An infinitesimal motion can help a neighbouring gap, even without contact."""

import numpy as np
import pytest
import shapely as sh
from scipy.optimize import approx_fprime

from seams.pack import pack
from seams.potential import Potential, Probes
from tests.test_siting import inputs


def model(tmp_path, linear=False, nf=41):
    rng = np.random.default_rng(42)
    f = tmp_path / "potential.npz"
    width = [nf, 4] if linear else [nf, 7, 9, 4]
    state = dict(layers=len(width) - 1, mean=rng.normal(size=nf) * 0.12, std=0.25 + rng.random(nf))
    for j, (n, m) in enumerate(zip(width, width[1:])):
        state[f"w{j}"] = rng.normal(size=(m, n)) * 0.25
        state[f"b{j}"] = rng.normal(size=m) * 0.1
    np.savez(f, **state)
    return Potential(f, weight=0.15, steps=9, log=0.32)


@pytest.mark.parametrize("linear", [True, False])
@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("curved", [True, False])
def test_network_and_full_rigid_pullback(tmp_path, linear, joint, curved):
    from seams.accord import Coupled
    from seams.pack import _Boundary
    from seams.rim import Rim

    jobs, rect, centres = inputs()
    value = model(tmp_path, linear, 69 if joint else 41)
    rim = None
    if curved:
        domain = rect.difference(sh.Point(2.4, 1.4).buffer(0.61))
        rim = Rim(_Boundary(domain, 3))
    p = (Coupled if joint else Probes)(jobs, rect.bounds, 29.3, rim=rim)
    pose = np.column_stack([centres, [0.17, -0.42, 2.4], [0.65, 0.85, 0.66]])
    pose[1, :2] = [0.99, 0.99]

    def objective(z):
        f, _ = p.features(z.reshape(-1, 4))
        return value.evaluate(f)[0]

    x, back = p.features(pose)
    pred = value.predict(x)
    e, g = value.evaluate(x)
    correct = (
        (1.0 - pred) @ np.array([1.0, value.keep, value.quality, 0.0])
    ).sum() - value.log * np.log(pred[:, 0]).sum()
    assert e == pytest.approx(correct, rel=1.0e-9)
    points, r = p.disks(pose)
    dp, dr = np.zeros_like(points), np.zeros_like(r)
    grad = back(g, dp, dr)
    # Check the dependence on every neighbouring disk as well as the owner.
    dx = points - pose[p.ids, :2]
    torque = dx[:, 0] * dp[:, 1] - dx[:, 1] * dp[:, 0]
    add = np.column_stack([dp, torque, (dx * dp).sum(1) / pose[p.ids, 3] + dr * p.radii])
    np.add.at(grad, p.ids, add)
    assert np.abs(grad[1, :]).sum() > 1e-5
    finite = approx_fprime(pose.ravel(), objective, epsilon=1.0e-7)
    np.testing.assert_allclose(grad.ravel(), finite, atol=2.0e-5, rtol=1.0e-4)


def test_refinement_preserves_upright_and_multiplicity(tmp_path):
    jobs, rect, centres = inputs()
    a = pack(jobs[:2], sh.box(0, 0, 80, 80), 9, 294, upright=True, steps=22)
    b = pack(jobs[:2], sh.box(0, 0, 80, 80), 9, 294, upright=True, steps=22, refine=model(tmp_path))
    assert a.names == b.names
    assert len(a.openings) == len(b.openings)
    assert (b.poses[:, 2] == 0.0).all()
    assert np.linalg.norm(a.poses - b.poses) > 0.0001
    c = pack([jobs[1]], sh.box(0, 0, 80, 80), 9, 294, steps=22, refine=model(tmp_path))
    assert not c.openings


def test_same_material_different_owners():
    from seams.accord import coherence

    q = np.array([[[0.0, 0.0], [0.91, 0.0]]])
    points = q[0].copy()

    def features(owners):
        return coherence(q, np.array([0]), points, np.array(owners), np.array([0.1, 0.1]))[0]

    same = features([1, 1])
    distinct = features([1, 2])
    np.testing.assert_array_equal(features([2, 4]), distinct)
    np.testing.assert_array_equal(same[:, [0, 2]], distinct[:, [0, 2]])
    assert same[0, 1] > 0.5 and abs(distinct[0, 1]) < 1e-12
    np.testing.assert_allclose(features([0, 0]), 0, atol=1e-15)
