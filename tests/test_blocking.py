"""Equivalence to explicit cuts, angular reciprocity and graph gradients."""
from itertools import combinations
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from scripts.blocking import closure, contacts, movement
from scripts.train_routes import LOCK
from scripts.reciprocal import shift


def test_strong_threshold_all_cuts():
    rng = np.random.default_rng(625)
    torch.set_num_threads(1)
    for n in range(2, 9):
        x = rng.random((15, n, n))
        bottleneck = closure(torch.from_numpy(x)).amin((-2, -1)).numpy()
        cuts = []
        for k in range(1, n):
            for ids in combinations(range(n), k):
                rest = sorted(set(range(n)).difference(ids))
                cuts.append(x[:, ids][:, :, rest].max((1, 2)))
        np.testing.assert_array_equal(bottleneck, np.min(cuts, axis=0))


def test_opposite_directions():
    torch.manual_seed(263)
    p = torch.randn(4, 5, 28, 29, dtype=torch.float64).softmax(1)
    a = .075+torch.linspace(.0, torch.pi, 10, dtype=p.dtype)
    forward = contacts(p, a)
    backward = contacts(p, a+torch.pi)
    torch.testing.assert_close(forward, backward.transpose(-2, -1))
    perm = torch.randperm(p.size(1))
    torch.testing.assert_close(contacts(p[:, perm], a), forward[:, :, perm][:, :, :, perm])


def test_planar_contact():
    # 16-pixel contact with a horizontal normal, no vertical approach.
    part = torch.zeros(1, 2, 16, 16, dtype=torch.float64)
    part[:, 0, :, :8] = 1
    part[:, 1, :, 8:] = 1
    a = torch.tensor([0., .5*torch.pi, torch.pi], dtype=part.dtype)
    f = contacts(part, a, smooth=1)
    assert f[0, 0, 0, 1] == pytest.approx(8., abs=1.e-6)
    assert f[0, 0, 1, 0] == 0.
    assert f[0, 1].sum() == 0.
    assert f[0, 2, 1, 0] == pytest.approx(8., abs=1.e-6)


def test_backward():
    torch.manual_seed(1401)
    scores = (torch.randn(3, 5, 12, 12)*.1).requires_grad_()
    term = movement(scores, scores, LOCK, .45)
    term.backward()
    assert torch.isfinite(scores.grad).all() and scores.grad.abs().max() > 0


def test_terminals_follow_augmentation():
    array = torch.arange(64).view(1, 1, 1, 8, 8)
    sites = torch.tensor([[[7, 45, 28, 12]]])
    seen = set()
    for i in range(8):
        new, _, z = shift(array, None, sites, i)
        torch.testing.assert_close(new.flatten()[z], sites)
        seen.add(tuple(z.flatten().tolist()))
    assert len(seen) == 8
