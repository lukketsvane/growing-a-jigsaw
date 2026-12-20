"""Independent enumeration of the exact tolerance integral."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.routes import margins
from scripts.spectrum import atoms, jumps, paired_sweep, probability, rising


def direct(field, a, w, owners, scale, shared):
    """Integrate over the score thresholds first and retain *all* donors."""
    p, q = (0.45, 0.93), (0.52, 0.91)
    knots = np.unique(field[field > 0])
    out = np.zeros(len(w))
    lower = 0.0
    for upper in knots:
        s = 0.5 * (lower + upper)
        keep = field > s
        ink = (a * keep).sum(-1)
        support = w @ keep.T
        support[np.arange(len(owners)), owners] = 0.0
        give = support.max(-1)
        x = np.clip((ink[owners] - p[0]) / (p[1] - p[0]), 0, 1)
        y = np.clip((give - q[0]) / (q[1] - q[0]), 0, 1)
        joint = np.minimum(x, y) if shared else x * y
        out += joint * (math.exp(-lower / scale) - math.exp(-upper / scale))
        lower = upper
    return out


def evaluate_batch(seed, shared):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    k = 17
    g = 7
    z = torch.tensor(rng.integers(-4, 5, (1, n, 1, k)), dtype=torch.double)
    field = margins(z)
    a = rng.uniform(0.0, 1.0, (n, k))
    a[rng.uniform(0, 1, (n, k)) < 0.58] = 0.0
    a /= np.maximum(1e-8, a.sum(-1, keepdims=True))
    w = rng.uniform(0, 1, (g, k)) ** 4
    idx = np.arange(g) % n
    # Some gaps are mostly outside the sheet. Include ties and zero atoms.
    for j in range(g):
        if j % 3 == 0:
            w[j, (field[0, (idx[j] + 1) % n, 0].numpy() <= 0)] = 0
    w /= np.maximum(1e-8, w.sum(-1, keepdims=True))
    w[-1] *= 0.49
    source = torch.arange(k)[None, None].expand(1, n, -1)
    where = torch.arange(k)[None, None].expand(1, g, -1)
    _, data = atoms(
        field,
        source,
        torch.from_numpy(a[None]),
        torch.from_numpy(idx[None]),
        where,
        torch.from_numpy(w[None]),
    )
    s, delta = paired_sweep(*data, p=0.69, q=0.715, dp=0.24, dq=0.195, independent=not shared)
    assert (delta >= -1e-12).all()
    assert (delta.sum(-1) <= 1 + 1e-12).all()
    for scale in (0.01, 0.9, 6.0):
        calc = probability(s, delta, scale)[0].numpy()
        expected = direct(field[0, :, 0].numpy(), a, w, idx, scale, shared)
        np.testing.assert_allclose(calc, expected, rtol=0.0, atol=2e-14)
    return int(np.count_nonzero(expected))


@pytest.mark.parametrize("shared", [False, True])
def test_both_integrals_match_direct_enumeration(shared):
    assert sum(evaluate_batch(i, shared) for i in range(30)) > 0


def test_atoms_on_opposite_sides_and_exact_quotas():
    s = torch.tensor([0.15, 0.85, 0.67], dtype=torch.double)
    a = torch.tensor([0.1, 0.7, 0.2], dtype=torch.double)
    d = torch.tensor([0.69, 0.2, 0.1], dtype=torch.double)
    w = torch.tensor([0.6, 0.15, 0.25], dtype=torch.double)
    values, weight = paired_sweep(s, a, d, w, p=0.89, q=0.75, dp=0, dq=0)
    assert values[weight > 0].tolist() == [0.2]
    assert probability(values, weight, 1.0).item() == pytest.approx(1.0 - math.exp(-0.2))
    assert torch.equal(jumps(rising(a, 0.3, 0)), torch.tensor([0.0, 1.0, -1.0], dtype=torch.double))


def test_gradient_matches_finite_differences():
    s = torch.tensor([0.46, 0.75, 0.67, 0.95], dtype=torch.double, requires_grad=True)
    a = torch.tensor([0.22, 0.28, 0.11, 0.39], dtype=torch.double)
    d = torch.tensor([0.29, 0.87, 0.79, 0.53], dtype=torch.double, requires_grad=True)
    w = torch.tensor([0.15, 0.44, 0.2, 0.21], dtype=torch.double)

    def loss(s, d):
        v, j = paired_sweep(s, a, d, w, p=0.8, q=0.75, dp=0.15, dq=0.20)
        return probability(v, j, 0.8)

    assert torch.autograd.gradcheck(loss, (s, d))
    g = torch.autograd.grad(loss(s, d), (s, d))
    assert all(v.abs().sum() > 0 for v in g)


def test_disjoint_support_cannot_use_another_majority_if_one_disappears():
    # A and B have only 40% each. Counting total foreign mass would accept.
    z = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0, 4.0], [3.0, 5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 8.0, 3.0, 0.0]]]
    )
    a = torch.arange(5)[None, None].expand(1, 3, -1)
    _, data = atoms(
        z, a, torch.ones_like(z) / 5, torch.tensor([[0]]), a[:, :1], torch.ones_like(z[:, :1]) / 5
    )
    v, j = paired_sweep(*data, p=0.15, dp=0.01)
    assert probability(v, j, 0.1).item() == 0.0
