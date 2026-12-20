"""Cross-check the paper puzzles against the archived cuts and routing graph."""

import numpy as np
import pytest

from scripts.rings import (
    CENTRE,
    CIRCUIT,
    INNER,
    NORTH,
    START,
    audit,
    first_sheet,
    solution,
)
from scripts.ways import PORTS
from seams.itinerary import Plan, cycles, seam_error, trace


def test_seven_to_nineteen():
    assert audit() == {
        "seven_routes": 6,
        "nineteen_unrestricted": 1284,
        "nineteen_matching": 72,
        "inner_bends": {(2, 4, 1): 24, (3, 3, 1): 48},
        "unchanged_sites": {0: 144, 1: 168, 2: 120},
        "five_straights_on_rim": {(4, 10, 5): 12, (4, 8, 7): 12, (5, 8, 6): 36},
    }


def test_one_exchange_suffices():
    before, after = first_sheet(), solution()
    before.turns[CENTRE] -= 1
    assert before.turns[:7] == [0] * 7
    trace(PORTS[:7], Plan(list(INNER), before.turns[:7], list(range(7)), True))
    assert before.cells[CENTRE] == after.cells[NORTH] == (0, 0)
    assert before.cells[NORTH] == after.cells[CENTRE] == (0, -2)
    assert after.turns[:7] == [0, 0, -2, -1, 2, -1, -2]
    assert before.turns[7:] == after.turns[7:]
    assert tuple(after.cells[j] for j in after.order) == CIRCUIT
    graph, ends = trace(PORTS, after)
    assert not ends and len(graph) == len(START)
    valid = list(cycles(START, PORTS))
    assert len(valid) == 72

    # Compare named edges with the original inventory-aware cycle search.
    def edges(sites):
        return {frozenset((a, b)) for a, b in zip(sites, (*sites[1:], sites[0]), strict=True)}

    assert edges(CIRCUIT) in [edges([START[j] for j in p]) for p in valid]


def test_printed_geometry():
    pytest.importorskip("reportlab")
    import shapely as sh

    from paper.reader import ANGLES, THE_ORDER, crew, ink_paths, matrix

    pieces, people = crew()
    assert len(pieces) == 42
    assert "".join(chr(65 + THE_ORDER.index(i)) for i in range(len(people))) == "BEDAC"
    for j, k in enumerate(THE_ORDER):
        xy = sh.get_coordinates(people[k])
        cut = xy @ matrix(ANGLES[j])
        np.testing.assert_allclose(cut @ matrix(-ANGLES[j]), xy, atol=1e-10)
    arcs = [line for _, line in ink_paths()]
    for plan in [Plan(list(INNER), [0] * 7, list(range(7)), True), solution()]:
        mm, angle = seam_error(arcs, plan, 54)
        assert mm < 1e-8 and angle < 0.2
