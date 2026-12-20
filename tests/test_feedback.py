"""Two independent implementations of the repeated interaction."""
from types import SimpleNamespace
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from scripts.exchange import Exchange
from scripts.network import export, from_numpy
from scripts.routes import connected
from seams.feedback import rooted, update
from seams.predict import Field
from threadpoolctl import threadpool_limits


def parity(model, reference):
    rng = np.random.default_rng(42)
    n = 5
    h, w = 32, 24
    panel = SimpleNamespace(views=[SimpleNamespace(rect=np.s_[:, :]) for _ in range(n)],
                            shape=(h, w))
    x = rng.integers(-127, 128, (n, 12 if model.prior else 10, h, w), dtype=np.int8)
    x[:, 9] = 92
    x[:, 3] = np.abs(x[:, 3])
    with torch.no_grad(), threadpool_limits(limits=1):
        a = reference.board(torch.from_numpy(x[None]).float()/127.).numpy()
        b = np.stack(update(panel, x, model))
    np.testing.assert_allclose(a[0], b, atol=4.e-5)


@pytest.mark.parametrize("large", (False, True))
def test_rooted_cpu(large):
    rng = np.random.default_rng(42)
    mask = rng.normal(size=(1, 4, 36, 24)).astype(np.float32)
    z = torch.from_numpy(mask)
    source = torch.rand_like(z)
    flag = torch.full((1, 4, 1, 1), large)
    got = connected(z, source, flag, 11).numpy()
    for j in range(4):
        margin = mask[0, j]-np.delete(mask[0], j, axis=0).max(0)
        expected = rooted(margin, source.numpy()[0, j], large, 11)
        np.testing.assert_allclose(got[0, j].clip(-5., 5.), expected.clip(-5., 5.))


@pytest.mark.parametrize("mode,prior,through", [(1, 2, True), (2, 1, False), (0, 0, False),
                                                (3, 0, True)])
def test_shared_feedback(mode, prior, through, tmp_path):
    torch.manual_seed(71)
    net = Exchange(prior=prior, rounds=2, mode=mode, through=through)
    file = tmp_path/"exchange.npz"
    export(net, file)
    reference = from_numpy(file)
    parity(Field(file), reference)
    data = torch.rand(2, 3, 12 if prior else 10, 24, 32)
    out = reference.board(data)
    other = reference.board(data[:, [1, 2, 0]])
    torch.testing.assert_close(other, out[:, [1, 2, 0]], atol=2.e-5, rtol=2.e-5)
    out.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in reference.parameters())
