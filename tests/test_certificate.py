"""An exhaustive oracle for the simultaneous anonymous-neighbour guarantee."""

from itertools import product

import numpy as np
import pytest

from scripts.certificate import grid_fields, measure, tie_attack, weighted_threshold


def options(x, eps):
    # Independent intervals at each pixel. A tie is possible exactly when
    # a lower endpoint of the top score meets another upper endpoint.
    lo = x - eps
    hi = x + eps
    unique = [i for i in range(len(x)) if hi[i] > np.delete(lo, i).max()]
    if np.sort(x)[-1] - np.sort(x)[-2] <= 2 * eps:
        unique.append(-1)
    return unique


def paths(assignment, roots):
    # Explicit graph walk on a 2 by 3 grid with point footprints.
    edges = [[1, 3], [0, 2, 4], [1, 5], [0, 4], [1, 3, 5], [2, 4]]
    groups = []
    for i, seed in enumerate(roots):
        todo = [seed]
        seen = set()
        while todo:
            u = todo.pop()
            if u in seen or assignment[u] != i:
                continue
            seen.add(u)
            todo.extend(edges[u])
        groups.append(seen)
    return np.array([[x in g for x in range(6)] for g in groups])


def bottleneck(z, roots):
    # A different implementation. Enumerate paths via a Floyd recurrence.
    n = z.shape[0]
    margins = np.stack([z[i] - np.delete(z, i, axis=0).max(0) for i in range(n)])
    cap = np.full((n, 6, 6), -np.inf)
    for i in range(6):
        for j in range(6):
            if abs(i // 3 - j // 3) + abs(i % 3 - j % 3) <= 1:
                cap[:, i, j] = np.minimum(margins[:, i], margins[:, j])
    for h in range(6):
        cap = np.maximum(cap, np.minimum(cap[:, :, h, None], cap[:, None, h, :]))
    return cap[np.arange(n), roots]


def oracle(seed):
    rng = np.random.default_rng(seed)
    roots = [0, 2, 4]
    labels = np.array([0, 2, 1, 0, 2, 1])
    z = rng.integers(-2, 3, (3, 6))
    z[labels, np.arange(6)] += rng.integers(1, 6, (6,))
    z[np.arange(3), roots] += 3
    ink = np.equal(np.arange(3)[:, None], labels)
    owner = np.array([0, 1, 1, 2, 2])
    ids = np.array([[4, 3], [4, 5], [0, 3], [2, 5], [1, 0]])
    mass = np.array([[0.5, 0.5], [0.4, 0.6], [0.5, 0.5], [0.25, 0.75], [0.50, 0.25]])
    R = bottleneck(z, roots)
    outcomes = []
    for p, q in [(0.5, 0.4), (0.5, 0.75), (1.0, 0.75)]:
        outcomes.append(measure(R, ink, owner, ids, mass, p, q)[-1])
    checked = 0
    for epsilon in (0.0, 0.5, 1.0, 1.5):
        allowed = [options(col, epsilon) for col in z.T]
        assignment = list(product(*allowed))
        as_masks = np.stack([paths(a, roots) for a in assignment])
        checked += len(assignment)
        recall = (as_masks * ink).sum(2) / ink.sum(1)
        shares = (as_masks[:, :, ids] * mass).sum(-1)
        shares[:, owner, np.arange(len(owner))] = 0
        best = shares.max(1)
        for out, (p, q) in zip(outcomes, [(0.5, 0.4), (0.5, 0.75), (1.0, 0.75)]):
            actual = ((best >= q) & (recall[:, owner] >= p)).sum(1)
            assert actual.min() == np.count_nonzero(out > 2.0 * epsilon)
        attacked = tie_attack(z, epsilon)
        assert np.max(np.abs(attacked - z)) <= epsilon
        r = bottleneck(attacked, roots)
        np.testing.assert_array_equal(R > 2.0 * epsilon, r > 0.0)
    return checked


def test_independent_search():
    assert sum(oracle(k) for k in range(32)) > 200


def test_large_footprints_and_clipped_windows():
    # A tied top candidate is never counted. Strict majority is optional.
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(4).reshape(2, 2), 8, 0).repeat(8, 1)
    z = (labels[None] == np.arange(4)[:, None, None]).astype(np.float32)
    source = z.copy()
    z += rng.integers(-2, 3, z.shape).astype(np.float32) / 8
    for large in [False, True]:
        raw = grid_fields(z, source, large=large)
        for epsilon in (0.0, 0.25, 0.3125, 0.4375, 0.5):
            attack = tie_attack(z, epsilon)
            r = grid_fields(attack, source, large=large)
            np.testing.assert_array_equal(raw > 2.0 * epsilon, r > 0.0)
    assert weighted_threshold([1, 0.5, -1], [0.3, 0.3, 0.1], 0.75) == -np.inf
    assert weighted_threshold([1, 0.5, -1], [0.3, 0.3, 0.1], 0.6) == 0.5
    with pytest.raises(ValueError):
        weighted_threshold([1], [1], 0.0)


def test_distances_equal_explicit_mixing():
    """Enumerate all possible source pixels. Any non-win can force a tie."""
    from scipy.spatial.distance import cdist

    from scripts.certificate import clearance, support

    rng = np.random.default_rng(998)
    h, w = 16, 24
    y, x = np.indices((h, w))
    centres = np.array([[3, 5], [12, 4], [6, 18]])
    z = np.stack([-((x - b) ** 2 + (y - a) ** 2) for a, b in centres])
    z += rng.integers(-2, 3, z.shape)
    z[0, 2, 2] = z[2, 2, 2] = 50
    spacing = (0.50, 0.75)
    d = cdist(
        np.column_stack([y.ravel(), x.ravel()]) * spacing,
        np.column_stack([y.ravel(), x.ravel()]) * spacing,
    )
    margins = np.stack([z[i] - np.delete(z, i, axis=0).max(0) for i in range(len(z))])
    radii = clearance(z, spacing)
    for large in [True, False]:
        out = support(radii, z, large, 9)
        for radius in (0.0, 0.50, 0.75, 1.25, 1.9, 11.0):
            robust = np.stack(
                [(margins.reshape(3, -1)[:, row <= radius] > 0).all(1) for row in d], axis=-1
            ).reshape(3, h, w)
            np.testing.assert_array_equal(radii > radius, robust)
            np.testing.assert_array_equal(out > radius, support(robust, z, large, 9) > 0)
    z[1] = 1000
    assert np.isinf(clearance(z)[1]).all()
    assert np.isinf(support(clearance(z), z)[1]).all()


def test_combined_adversary_with_convex_witness():
    """Find a concrete tie at every location whose worst rival can catch it."""
    from scripts.certificate import score_margins

    rng = np.random.default_rng(222)
    for _ in range(32):
        z = rng.normal(size=(4, 4, 10))
        z[0, :, :6] += 3
        for eps in (0.0, 0.125, 0.5):
            # Adversary may interpolate towards any immediate horizontal neighbour.
            m = score_margins(z)
            for x in range(10):
                for y in range(4):
                    origin = z[:, y, x]
                    i = origin.argmax()
                    neighbours = z[:, y, max(x - 1, 0) : x + 2]
                    bound = m[i, y, max(x - 1, 0) : x + 2].min() - 2 * eps
                    diffs = neighbours[i : i + 1] - neighbours
                    diffs[i] = np.inf
                    j, k = np.unravel_index(diffs.argmin(), diffs.shape)
                    v = neighbours[:, k].copy()
                    v[i] -= eps
                    v[j] += eps
                    assert np.isclose(v[i] - v[j], bound)
                    if bound <= 0:
                        d = origin[i] - origin
                        delta = (v - v[i]) + d
                        ratios = d[delta > 0] / delta[delta > 0]
                        a = ratios.min()
                        mix = (1 - a) * origin + a * v
                        assert 0.0 <= a <= 1.0 + 1.0e-12
                        assert np.isclose(np.sort(mix)[-2], mix.max())
