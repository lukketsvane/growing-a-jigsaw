"""Check both the zero-temperature loss and the gradients used to train."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.certificate import measure
from scripts.routes import connected
from scripts.survival import exact, paired_risk, scores_to_reach
from scripts.train_routes import RISKS


def data():
    rng = torch.Generator().manual_seed(7)
    a = torch.arange(24, dtype=torch.float64)
    x, y = torch.meshgrid(a, a, indexing="xy")
    d = torch.stack([36.0 - (x - i) ** 2 - (y - j) ** 2 for i, j in [(5, 6), (16, 7), (9, 18)]])
    z = torch.stack([d, d]) * 0.004 + 0.01 * torch.randn((2, 3, 24, 24), generator=rng)
    source = z.unsqueeze(2).repeat(1, 1, 10, 1, 1)
    source[0, :, 9] = 0.65
    source[1, :, 9] = 0.46
    ink = (d > 24).double().expand(2, -1, -1, -1)
    owner = torch.tensor([[0, 1, 1, 2, -1], [0, 2, 2, 2, 1]])
    ids = torch.randint(0, 24**2, (2, 5, 7), generator=rng)
    ids[0, 0] = 24 * 5 + 17
    ids[1, 2] = 24 * 6 + 5
    mass = torch.rand((2, 5, 7), generator=rng, dtype=z.dtype)
    mass = mass / mass.sum(2, keepdim=True)
    mass[:, 3] *= 0.68
    return z, source, ink, owner, ids, mass


def test_zero_temperature_equals_weighted_order():
    z, x, ink, owner, ids, mass = data()
    for trial in ["risk", "risk-local", "risk-point", "risk-shift"]:
        reach = scores_to_reach(z, x, RISKS[trial])
        ref = []
        for b in (0, 1):
            valid = owner[b] >= 0
            c = measure(
                reach[b].numpy(),
                ink[b].numpy(),
                owner[b, valid].numpy(),
                ids[b, valid].numpy(),
                mass[b, valid].numpy(),
            )[-1]
            ref.extend(c)
        assert len(ref) == 9
        assert np.sum(np.array(ref) > 0) >= 1
        for eps in (0.0, 0.01, 0.035, 0.2):
            alive = exact(reach, ink, owner, ids, mass, eps)
            np.testing.assert_array_equal(alive[owner >= 0].numpy(), np.array(ref) > 2 * eps)
            assert not alive[:, 3].any()
            assert not alive[0, 4]


def test_finite_gradients_and_monotonicity():
    torch.set_num_threads(1)
    z, x, *areas = data()
    for spec in RISKS.values():
        u = z.clone().requires_grad_()
        loss = paired_risk(u, x, spec, torch.tensor(0.35), *areas)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(u.grad).all()
        assert u.grad.abs().max().item() > 0.0
    reach = connected(z, x[:, :, 0], x[:, :, 9, :1, :1] > 0.625, steps=32)
    assert torch.all(scores_to_reach(z, x, RISKS["risk-shift"]) <= reach)
    assert torch.allclose(scores_to_reach(z, x, RISKS["risk"]), reach)
