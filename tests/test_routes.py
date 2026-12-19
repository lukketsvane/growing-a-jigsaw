"""Check the score-space certificate against direct threshold reachability."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from scripts.routes import connected, margins, witness, route_objective


def flood(delta, source, radius, steps):
    """Threshold first, then do a conventional graph search."""
    h, w = source.shape
    values = source.reshape(h//2, 2, w//2, 2).mean((1, 3))
    root = np.unravel_index(values.argmax(), values.shape)
    out = np.zeros_like(delta, dtype=bool)
    queue = [(root, 0)]
    visited = set()
    for (a, b), depth in queue:
        if ((a, b) in visited or depth > steps or not 0 <= a < h//2
                or not 0 <= b < w//2):
            continue
        visited.add((a, b))
        cut = np.s_[max(0, 2*a-radius):2*a+2+radius, max(0, 2*b-radius):2*b+2+radius]
        if (delta[cut] > 0).all():
            out[cut] = True
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    queue.append(((a+i, b+j), depth+1))
    return out


@pytest.mark.parametrize("large", [False, True])
def test_threshold_and_projection_commute(large):
    torch.set_num_threads(1)
    rng = np.random.default_rng(21603)
    z = torch.tensor(rng.normal(size=(1, 4, 20, 32)))
    z = torch.nn.functional.avg_pool2d(z, 7, 1, 3)
    source = z.clone()
    big = torch.full((1, 4, 1, 1), large)
    observed = connected(z, source, big, steps=4)[0].numpy()
    delta = margins(z)[0].numpy()
    total = 0
    for i, d in enumerate(delta):
        for t in (-.18, -.07, 0., .04, .08):
            expected = flood(d-t, source[0, i].numpy(), 1+int(large), 4)
            total += int(expected.sum())
            np.testing.assert_array_equal(observed[i] > t, expected)
    assert total > 0


def test_exact_radius_for_fixed_recipient():
    torch.set_num_threads(1)
    h, w = 12, 12
    raw = torch.zeros(1, 3, h, w, dtype=torch.float64)
    raw[:, 1, :, :10] = .34
    raw[:, 1, :, 3:6] = .16
    raw[:, 2, :, 10:] = 1.
    source = torch.zeros_like(raw)
    source[:, 1, 3, 0] = 1.
    big = torch.zeros(1, 3, 1, 1, dtype=torch.bool)
    sites = torch.tensor([[[r*w+u for r in range(2, 7) for u in range(6, 9)]]])
    owner = torch.tensor([[0]])
    def margin(z):
        ramp = connected(z, source, big, steps=6)
        c, _, _, _ = witness(ramp, owner, sites)
        return float(c)
    assert margin(raw) == pytest.approx(.16)
    for eps in (.079, .081):
        v = raw+eps
        v[:, 1] -= 2*eps
        assert margin(v) == pytest.approx(.16-2*eps)


def test_donor_ids_are_exchangeable_and_backward_is_finite():
    torch.set_num_threads(1)
    rng = np.random.default_rng(717)
    z = torch.tensor(rng.normal(size=(2, 3, 20, 20)), requires_grad=True)
    x = torch.tensor(rng.normal(size=(2, 3, 10, 20, 20)))
    sites = torch.tensor(rng.integers(0, 400, size=(2, 4, 15)))
    who = torch.tensor([[0, 1, 2, -1], [1, 0, -1, -1]])
    result = route_objective(z, x, who, sites)[0]
    perm = [1, 2, 0]
    changed = torch.where(who < 0, -1, (who-1) % 3)
    other = route_objective(z[:, perm], x[:, perm], changed, sites)[0]
    torch.testing.assert_close(result, other)
    result.backward()
    assert z.grad.isfinite().all() and z.grad.abs().sum() > 0
