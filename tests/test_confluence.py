"""Path oracle, invariance, gradients and portability for competitive messages."""

from types import SimpleNamespace

import numpy as np
import pytest

from seams.confluence import communicate, diffuse
from seams.predict import Field


def enumerated(cap, initial, steps, toll):
    """Enumerate walks. Evaluate the distance toll directly at every visited site."""
    answer = initial.copy()
    h, w = cap.shape

    def visit(path):
        i, j = path[-1]
        d = len(path) - 1
        score = min(
            [initial[path[0]] - d * toll]
            + [cap[q] - (d - k) * toll for k, q in enumerate(path) if k]
        )
        answer[i, j] = max(answer[i, j], score)
        if d < steps:
            for a in range(max(0, i - 1), min(h, i + 2)):
                for b in range(max(0, j - 1), min(w, j + 2)):
                    visit(path + [(a, b)])

    for i, j in np.ndindex(h, w):
        visit([(i, j)])
    return answer


@pytest.mark.parametrize("toll", [0.0, 0.004, 0.095])
def test_walk_oracle(toll):
    rng = np.random.default_rng(814)
    for steps in [0, 1, 2, 4]:
        cap = rng.uniform(-0.7, 0.7, (2, 3)).astype(np.float32)
        initial = np.full_like(cap, -0.75)
        initial[0, 0] = cap[0, 0]
        initial[1, 2] = cap[1, 2]
        expected = enumerated(cap, initial, steps, toll)
        np.testing.assert_allclose(diffuse(cap, initial, steps, toll), expected, atol=2e-7)
        torch = pytest.importorskip("torch")
        from scripts.confluence import diffuse as graph

        actual = graph(torch.tensor(cap)[None], torch.tensor(initial)[None], steps, toll)
        np.testing.assert_allclose(actual[0].numpy(), expected, atol=2e-7)


@pytest.mark.parametrize("mode", range(6))
def test_deploy_and_learn(tmp_path, mode):
    torch = pytest.importorskip("torch")
    from scripts.confluence import Confluence
    from scripts.network import export, from_numpy

    torch.manual_seed(23)
    z = torch.randint(-127, 127, (1, 4, 12, 32, 28), dtype=torch.int8)
    x = z.float() / 127
    p = SimpleNamespace(
        shape=(32, 28), views=[SimpleNamespace(rect=(slice(None), slice(None))) for _ in range(4)]
    )
    net = Confluence(12, 2, mode, horizon=11, toll=0.005)
    with torch.no_grad():
        net.residual.weight.mul_(6.0)
    a = net.board(x)
    a.square().mean().backward()
    grads = [w.grad for w in net.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    if mode == 1:
        # Random, dense demand can saturate the return path at its bottleneck.
        # Also test a controlled field with a sparse, reachable target.
        net.zero_grad()
        probe = torch.zeros_like(x)
        probe[:, :, 0, 6:8, 6:8] = 1.0
        probe[:, :, 6, 12:14, 8:10] = 1.0
        with torch.no_grad():
            bias = net.predictors.bias.detach().clone()
            net.predictors.bias[1] = 0.45
            net.predictors.bias[2] = -0.10
        net.board(probe).square().sum().backward()
        with torch.no_grad():
            net.predictors.bias.copy_(bias)
        assert all(g.abs().sum() > 0 for g in net.predictors.weight.grad)
    f = tmp_path / "net.npz"
    export(net, f)
    b = np.array(list(communicate(p, z[0].numpy(), Field(f))))
    np.testing.assert_allclose(b, a[0].detach().numpy(), atol=3e-6)
    with torch.no_grad():
        perm = [1, 3, 2, 0]
        other = from_numpy(f).board(x[:, perm])
        torch.testing.assert_close(other, a[:, perm], atol=2e-6, rtol=0)


def test_cropped_order(tmp_path):
    pytest.importorskip("torch")
    from scripts.confluence import Confluence
    from scripts.network import export

    rng = np.random.default_rng(70)

    def rect(i, j, h, w):
        return SimpleNamespace(rect=(slice(i, i + h), slice(j, j + w)))

    boxes = [rect(0, 0, 20, 27), rect(4, 8, 24, 24), rect(8, 0, 20, 17), rect(0, 12, 28, 20)]
    data = [
        rng.integers(
            -127, 127, (12, sl[0].stop - sl[0].start, sl[1].stop - sl[1].start), dtype=np.int8
        )
        for sl in [v.rect for v in boxes]
    ]
    f = tmp_path / "net.npz"
    export(Confluence(), f)

    def run(boxes, views):
        return list(communicate(SimpleNamespace(views=boxes, shape=(28, 32)), views, Field(f)))

    for a, b, v in zip(run(boxes, data), reversed(run(boxes[::-1], data[::-1])), data):
        assert a.shape == v.shape[1:]
        np.testing.assert_allclose(a, b, atol=2e-6)
        assert np.isfinite(a).all()
    with pytest.raises(ValueError, match="align"):
        run([rect(1, 0, 20, 27)], data[:1])
