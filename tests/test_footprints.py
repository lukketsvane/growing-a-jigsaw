"""Compare the tensor implementation with explicit graph enumeration."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.certificate import disk_support
from scripts.footprints import rooted_disk


def reference(m, src, r, steps, tip):
    h, w = m.shape
    y, x = np.mgrid[:h, :w]
    footprints = [
        (x - u - 0.5) ** 2 + (y - v - 0.5) ** 2 <= r * r
        for v in range(0, h, 2)
        for u in range(0, w, 2)
    ]
    cap = [m[P].min() for P in footprints]
    start = np.argmax(src.reshape(h // 2, 2, w // 2, 2).mean((1, 3)))
    vals = np.full(len(cap), -np.inf)
    vals[start] = cap[start]
    index = np.arange(len(cap)).reshape(h // 2, w // 2)
    for _ in range(steps):
        old = vals.copy()
        for (i, j), k in np.ndenumerate(index):
            ids = index[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2]
            vals[k] = min(cap[k], old[ids].max())
    out = np.full((h, w), -np.inf)
    for v, p in zip(vals, footprints):
        out[p] = np.maximum(out[p], v)
    for _ in range(tip):
        old = out.copy()
        for (i, j), s in np.ndenumerate(m):
            out[i, j] = min(s, old[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2].max())
    return out


@pytest.mark.parametrize("steps,tip", [(0, 0), (2, 0), (5, 1), (3, 2)])
def test_against_discrete_disks_and_paths(steps, tip):
    rng = np.random.default_rng(128)
    radii = np.array([0.78, 1.59, 2.09, 2.35, 2.57, 2.96, 3.3])
    source = rng.normal(size=(len(radii), 8, 12))
    m = rng.normal(size=source.shape)
    out = rooted_disk(
        torch.tensor(m[None]),
        torch.tensor(source[None]),
        torch.tensor(radii[None, :, None, None]),
        steps,
        tip,
    )
    for i, r in enumerate(radii):
        expected = reference(m[i], source[i], r, steps, tip)
        np.testing.assert_array_equal(out[0, i].numpy(), expected)
        np.testing.assert_array_equal(
            disk_support(m[i : i + 1], source[i : i + 1], r, steps, tip)[0], expected
        )
        assert np.all(expected <= m[i])
