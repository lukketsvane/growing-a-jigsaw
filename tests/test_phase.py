"""Audit the phase equations separately from the downstream puzzle metrics."""
from dataclasses import replace
import pytest
torch = pytest.importorskip("torch")

from scripts.phase import BASE, COOLED, advance, laplace, phase_force, front


@pytest.mark.parametrize("spec", [BASE, COOLED])
def test_pair_sum(spec):
    torch.manual_seed(143)
    p = torch.rand(3, 5, 6, 8, dtype=torch.float64)
    p = p/p.sum(1, keepdim=True)
    m = torch.randn_like(p)
    obi = torch.zeros_like(p)
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            bias = m[:, i] + (m[:, j] if spec is BASE else -m[:, j])
            obi[:, i] += p[:, i]*p[:, j]*(p[:, i]-p[:, j]+.5*bias)
    torch.testing.assert_close(phase_force(p, m, spec.coupling), obi)
    if spec is COOLED:
        torch.testing.assert_close(obi.sum(1), torch.zeros_like(p[:, 0]))


def test_printed_cancellation():
    p = torch.tensor([[[[.25]], [[.75]]]])
    m = torch.tensor([[[[.2]], [[-.2]]]])
    even = phase_force(p, m, "printed")
    torch.testing.assert_close(even, phase_force(p, m*0, "printed"))
    assert not torch.allclose(even, phase_force(p, m, "difference"))


def test_no_flux_and_latent_heat():
    torch.manual_seed(1828)
    p = torch.rand(3, 5, 7, 9, dtype=torch.float64)
    p = p/p.sum(1, keepdim=True)
    t = torch.randn_like(p)
    active = torch.rand(3, 1, 7, 9) > .3
    assert torch.all(laplace(p, active)[~active.expand_as(p)] == 0)
    torch.testing.assert_close(laplace(p), laplace(p, active | ~active))
    for valid in (active, None):
        q, u = advance(p, t, BASE, valid)
        assert q.min() >= 0
        torch.testing.assert_close(q.sum(1), torch.ones_like(p[:, 0]))
        torch.testing.assert_close((u-q).sum((2, 3)), (t-p).sum((2, 3)))


def test_front_stops_per_board():
    seed = torch.zeros(2, 2, 14, 14)
    seed[0, 0, 0, 0] = seed[0, 1, 13, 13] = 1.
    seed[1, 0, 2:6, 5:8] = seed[1, 1, 9:12, 4:8] = 1.
    spec = replace(BASE, start="pinned")
    a, count = front(seed, spec)
    assert a.max(1).values.min() >= spec.fill
    assert count[0] > count[1]
    torch.testing.assert_close(front(seed[1:], spec)[0], a[1:])
