"""Paired changes must be properties of geometry, independent of trial order."""

import hashlib
import json

import numpy as np
import pytest

from scripts.response import instance
from tests.test_siting import inputs


def triplet():
    bank = inputs()[0][:2]
    kinds = np.arange(9) % 2
    who = np.repeat(np.arange(9), [len(bank[i].slots) for i in kinds])
    delta = np.random.default_rng(815)
    pose = np.zeros((3, 9, 4))
    pose[..., :2] = np.indices((3, 3)).reshape(2, 9).T + 0.5
    pose[..., 2] = delta.uniform(-0.75, 0.75, (3, 9))
    pose[..., 3] = delta.uniform(0.55, 0.91, (3, 9))
    return bank, dict(
        types=kinds,
        owner=who,
        pose=pose,
        pitch=33.0,
        ink=delta.uniform(0.81, 1, (3, 9)),
        iou=delta.uniform(0.37, 0.82, (3, 9)),
        width=delta.random((3, 9)) < 0.88,
        success=delta.random((3, len(who))) < 0.58,
    )


def test_response_has_no_access_to_outcomes_or_order():
    bank, row = triplet()
    x, y, w = instance(bank, row)
    assert x.shape == (len(row["owner"]), 3, 69)
    assert y.shape == (*x.shape[:2], 4)
    np.testing.assert_array_equal(y[..., 0], row["success"].T)
    np.testing.assert_array_equal(y[..., 1], row["ink"][:, row["owner"]].T >= 0.90)
    assert w[:, 0].sum() == pytest.approx(1)
    np.testing.assert_allclose(w[:, 1:].sum(0), 5 / 9)
    order = [2, 0, 1]
    moved = {k: row[k][order] for k in ("pose", "ink", "iou", "success", "width")}
    xx, yy, ww = instance(bank, {**row, **moved})
    np.testing.assert_allclose(xx, x[:, order])
    np.testing.assert_allclose(yy, y[:, order])
    np.testing.assert_allclose(ww, w)
    blinded = {k: np.zeros_like(row[k]) for k in ("ink", "iou", "success", "width")}
    np.testing.assert_array_equal(instance(bank, {**row, **blinded})[0], x)
    with pytest.raises(ValueError, match="opening labels"):
        instance(bank, {**row, "owner": row["owner"][::-1]})


@pytest.mark.parametrize("concordant", [False, True])
def test_symmetric_loss_and_its_gradient(concordant):
    torch = pytest.importorskip("torch")
    from scripts.response import loss_function, metrics

    x, y, w = instance(*triplet())
    if concordant:
        y[:, :, 0] = y[:, :1, 0]
    scores = torch.tensor(x[..., :4], requires_grad=True)
    truth, mass = torch.tensor(y), torch.tensor(w)
    weights = torch.tensor([1.0, 0.28, 0.75, 0.08], dtype=scores.dtype)

    def loss(a, b, rank=1.0):
        return loss_function(a, b, mass, weights, rank, 1.0)

    forward = loss(scores, truth)
    perm = [1, 0, 2]
    reverse = loss(scores[:, perm], truth[:, perm])
    torch.testing.assert_close(forward, reverse)
    if concordant:
        torch.testing.assert_close(forward, loss(scores, truth, 0.0))
    g = torch.autograd.grad(forward, scores)[0]
    h = torch.autograd.grad(reverse, scores)[0]
    assert torch.isfinite(g).all() and g.norm() > 0
    torch.testing.assert_close(g, h)
    observed = metrics(truth * 2.0 - 1.0, truth, mass)
    assert observed["order"] == (0.0 if concordant else 1.0)
    assert observed["changed"] == 2 * np.count_nonzero(np.ptp(y[..., 0], axis=1))


def test_split_training_and_inference_are_reproducible(tmp_path):
    pytest.importorskip("torch")
    from scripts.response import train

    x, y, w = instance(*triplet())
    cache = tmp_path / "pairs.npz"
    key = np.repeat([0, 1, 2], len(x))

    def fit(bias):
        features = np.concatenate([x, x, x + bias], axis=0).astype("float32")
        np.savez(
            cache,
            x=features,
            y=np.concatenate([y] * 3),
            w=np.concatenate([w] * 3),
            key=key,
            count=3,
            identity=np.asarray(["fixture"]),
            errors=0,
        )
        train(cache, tmp_path, "linear", 3, 3451, "cpu", split=2)
        file = tmp_path / "site-linear-3451.npz"
        info = json.loads(file.with_suffix(".json").read_text())
        assert info["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
        assert info["diff"] < 1.0e-6 and info["n_train"] == 2 * len(x)
        assert info["validation"][-1]["n"] == len(x)
        return file.read_bytes()

    # Held-back examples may change the diagnostic, never the fit or normaliser.
    assert fit(0.0) == fit(11.0)
