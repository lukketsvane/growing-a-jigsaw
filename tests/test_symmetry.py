"""One symmetry acts on the entire allocation experiment."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.reciprocal import shift
from scripts.survival import exact
from scripts.symmetry import measures
from scripts.train_routes import VARIANTS


def test_all_presets_for_paired_comparison_match():
    for a, b in (
        ("disk-long", "tip-control"),
        ("arm-paired", "pair-control"),
        ("arm-knuckle", "knuckle-control"),
        ("arm-clean", "arm-point"),
        ("turn-arm-paired", "turn-pair-control"),
        ("spine", "spine-control"),
    ):
        point = VARIANTS[b]
        assert point.disk == 0 and point.support == point.operator == "point"
        assert (
            replace(
                point,
                support=VARIANTS[a].support,
                operator=VARIANTS[a].operator,
                disk=VARIANTS[a].disk,
                tip=VARIANTS[a].tip,
            )
            == VARIANTS[a]
        )


def test_fields_ink_and_sparse_atoms_move_to_the_same_location():
    n = 12
    gen = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.rand(*shape, generator=gen)

    source = rand(2, 4, n, n)
    pixels = torch.arange(n * n).repeat(2, 4, 1)
    where = (rand(2, 21, 7) * n * n).long()
    mass = torch.softmax(rand(2, 21, 7), -1)
    owner = (rand(2, 21) * 4).long()
    margin = rand(2, 4, n, n) - 0.55
    observed = exact(margin, source, owner, where, mass, p=0.45, q=0.61)
    seen = set()
    for turn in range(8):
        new, _, remapped = shift(margin, owner, where, turn)
        dense = measures((source, owner, where, mass), n, turn)
        ip, weights, other, locs, mm = measures(
            (pixels, source.flatten(2), owner, where, mass), n, turn
        )
        seen.add(tuple(ip[0, 0].tolist()))
        assert torch.equal(owner, other)
        assert torch.equal(locs, remapped) and torch.equal(mm, mass)
        assert torch.equal(dense[0].flatten(2).gather(2, ip), weights)
        assert torch.equal(new.flatten(2).gather(2, ip), margin.flatten(2))
        np.testing.assert_array_equal(exact(new, *dense, p=0.45, q=0.61), observed)
    assert len(seen) == 8
