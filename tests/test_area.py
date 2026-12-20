"""Oracle comparisons for the area and correction-cost models."""

import numpy as np
import pytest
import shapely as sh

from scripts.integrals import fractions


def test_exact_mark_measure_with_a_clipped_end():
    r = sh.buffer(sh.LineString([[-2.0, 8.4], [5.3, 1.9]]), 1.81, quad_segs=8)
    ids, area = fractions(r, 14, 1.0)
    assert np.isclose(area.sum(), r.intersection(sh.box(0.0, 0.0, 14.0, 14.0)).area)
    assert np.all(area <= 1.0)
    assert len(set(ids)) == len(ids)
    assert area.sum() / r.area < 0.9


def test_local_cost_against_all_nearby_sites():
    torch = pytest.importorskip("torch")
    from scripts.area import envelope

    torch.manual_seed(456)
    a = torch.randn(1, 3, 7, 9)
    a[:, :, 2:4, 3:5] = -torch.inf
    b = envelope(a, 0.12, 3)
    y, x = torch.meshgrid(torch.arange(7), torch.arange(9), indexing="ij")
    for r in range(7):
        for c in range(9):
            dist = torch.maximum((y - r).abs(), (x - c).abs())
            score = (torch.minimum(a, torch.zeros_like(a)) - 0.12 * dist).masked_fill(
                dist > 3, -torch.inf
            )
            torch.testing.assert_close(b[:, :, r, c], score.amax((2, 3)))


def test_one_donor_is_required_and_masked_cells_are_free():
    torch = pytest.importorskip("torch")
    from scripts.area import transferred

    owner = torch.tensor([[0, 1, -1]])
    ids = torch.tensor([[[0, 1, 2, 3], [0, 1, 2, 3], [0, 0, 0, 0]]])
    weights = torch.tensor([[[0.20, 0.26, 0.18, 0.28], [0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 0.0]]])
    p = torch.tensor(
        [[[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]]]
    )
    take, valid = transferred(p, owner, ids, weights)
    torch.testing.assert_close(take, torch.tensor([[0.44, 0.40, 0.0]]))
    assert valid.tolist() == [[True, True, False]]


def test_zero_cost_cover_guarantees_projected_owner():
    torch = pytest.importorskip("torch")
    from scripts.area import envelope
    from scripts.routes import connected

    # A clean first drawing has a square body and a finger into its neighbour.
    s = torch.tensor([[[[-1.0] * 20] * 16, [[1.0] * 20] * 16]])
    s[:, 0, :, :8] = 0.8
    s[:, 1, :, :8] = 0.1
    s[:, 0, 4:10, 8:16] = 1.7
    s[:, 1, 4:10, 8:16] = 0.5
    L = torch.zeros((1, 2, 1, 1), dtype=torch.bool)
    # The source of a root is fixed independently of the scores. The first
    # maximal tile in a flat logit field might straddle a seam.
    source = torch.zeros_like(s)
    source[:, 0, 6:8, 2:4] = 1.0
    source[:, 1, 10:12, 16:18] = 1.0
    raw = connected(s, source, L, steps=24)
    hit = raw > 0.38
    assert hit.sum() > 100
    rng = torch.Generator().manual_seed(778)
    for _ in range(5):
        xp = s + 0.38 * (torch.rand(s.shape, generator=rng) - 0.5)
        q = envelope(connected(xp, source, L, steps=24), 0.03, 5)
        assert torch.all(q[hit] == 0.0)
        rival = q.flip(1)
        assert torch.all(rival[hit] < 0.0)


def test_area_loss_nan_safe_at_unreachable_sites():
    torch = pytest.importorskip("torch")
    from scripts.area import area_objective
    from scripts.train_routes import VARIANTS

    x = torch.randn(1, 4, 12, 16, 16, generator=torch.Generator().manual_seed(15))
    axes = torch.tensor([[0, 0, 1, -1, 2]])
    coords = torch.arange(40).reshape(1, 5, 8)
    mass = torch.ones_like(coords, dtype=torch.float) / 8
    for name in ("area", "area-plain", "area-strict", "area-local", "area-nofill"):
        s = torch.randn(1, 4, 16, 16, requires_grad=True)
        loss = area_objective(
            s, x, VARIANTS[name], 0.5, (x[:, :, 0] > 0).float(), axes, coords, mass
        )
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(s.grad).all()
        assert s.grad.abs().max() > 0.0


def test_mixed_scores_abstain_where_no_root_can_reach():
    torch = pytest.importorskip("torch")
    from dataclasses import replace
    from scripts.area import observation
    from scripts.train_routes import VARIANTS

    x = torch.zeros(1, 3, 12, 24, 24)
    x[0, 0, 0, 1:3, 1:3] = 1.0
    x[0, 1, 0, 9:11, 12:14] = 1.0
    x[0, 2, 0, 16:18, 19:21] = 1.0
    scores = x[:, :, 0].clone().requires_grad_()
    spec = replace(VARIANTS["area-blend"], steps=0, radius=0)
    p = observation(scores, x, spec, 1.0)
    assert p[0, :, 3, 22].sum().item() == 0.0
    assert p[0, 2, 16, 20].item() == 1.0
    assert torch.isfinite(p).all()
    p.square().sum().backward()
    assert torch.isfinite(scores.grad).all()
