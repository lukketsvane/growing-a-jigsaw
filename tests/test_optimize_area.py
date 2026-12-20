"""Make the untrained optimizer obey the same loss as the field."""

import numpy as np
import pytest
import shapely as sh

from seams.pack import pack
from tests.test_siting import inputs

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("convex", [False, True])
def test_direct_matched_loss_and_no_negative_example_case(convex):
    from scripts.optimize import quadrature, solutions

    jobs = inputs()[0]
    jobs = [jobs[1]] if convex else jobs[:2]
    box = sh.box(0.0, 0.0, 60.0, 60.0)
    layout = pack(jobs, box, 4, 921, steps=20)
    ink, owners, idx, mass = quadrature(layout, 64, "cpu")
    assert ink.shape == (1, 4, 64, 64)
    assert (ink.sum((-1, -2)) > 1).all()
    assert (owners >= 0).sum() == len(layout.openings)
    assert idx.shape == mass.shape and mass.shape[-1] > 0
    assert (mass.sum(-1) <= 1.0 + 1e-6).all()

    def run(spec):
        _, _, score = next(solutions(layout, [2], spec, lr=0.02))
        assert np.isfinite(score).all()
        return score

    direct = run("arm-clean")
    np.testing.assert_array_equal(direct, run("arm-clean"))
    # Even absent a recess, root-conditioned preservation changes gradients.
    assert not np.allclose(direct, run("arm-point"))


def test_reject_mislabelled_controls():
    from scripts.optimize import solutions

    with pytest.raises(ValueError, match="time-independent"):
        next(solutions(None, [1, 10], "arm-clean"))
    with pytest.raises(ValueError, match="dense"):
        next(solutions(None, [5], "disk-taper"))
