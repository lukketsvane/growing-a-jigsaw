"""Cross-check the port argument and the actual cut inventories."""

import hashlib
import json
import xml.etree.ElementTree as ET
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from scripts.ways import PORTS, layout
from seams.drawing import readback
from seams.itinerary import arrangements, cycles, point, sample, seam_error, trace
from seams.modules import MOVES, Rosette, location, rotation

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "farlei"


def test_opposite_sides_match_at_every_angle():
    t = Rosette()
    for i, move in enumerate(MOVES):
        np.testing.assert_allclose(
            t.run(i), t.run(i + 3)[::-1] + location(*move, t.r), atol=1.0e-11
        )
        for k in range(6):
            np.testing.assert_allclose(t.run(i) @ rotation(k), t.run(i + k), atol=1.0e-11)


def test_small_count_by_permutations():
    # An independent check that tries all 6! rooted orders first.
    sites = layout("rose").cells

    def at(j, k):
        x, y = sites[j]
        a, b = sites[k]
        return MOVES.index((a - x, b - y))

    raw = []
    for p in permutations(range(1, 7)):
        route = (0, *p)
        try:
            legs = [at(route[i - 1], route[i]) for i in range(7)]
        except ValueError:
            continue
        turns = [(legs[(j + 1) % 7] - legs[j]) % 6 for j in range(7)]
        if sorted(min(t, 6 - t) for t in turns) == [1] * 4 + [2] * 3:
            raw.append(route)
    assert len(raw) == 12
    got = list(cycles(sites, PORTS[:7]))
    assert set(raw) == set(got + [tuple([0, *q[:0:-1]]) for q in got])
    assert arrangements(PORTS[:7], len(got)) == 864


def test_full_count_and_example_paths():
    rng = np.random.default_rng(328)
    for name, num in dict(rose=6, field=72, ship=2, wing=2, eye=3, twins=4, tide=0).items():
        p = layout(name)
        ports = PORTS[: len(p.cells)]
        trace(ports, p)
        assert len(list(cycles(p.cells, ports))) == num
        if not num:
            continue
        q = sample(p.cells, ports, rng)
        arcs = []
        for a, b in ports:
            start, end = point(a, 54), point(b, 54)
            arcs.append([start, start * 0.9, end * 0.9, end])
        distance, angle = seam_error(arcs, q, 54)
        assert distance < 1e-10 and angle < 2e-6
    assert arrangements(PORTS, 72) // 6 == 1_337_720_832_000


def test_two_separate_loops_and_a_mismatch_do_not_count():
    p = layout("rose")
    p.turns[1] += 1
    with pytest.raises(ValueError):
        trace(PORTS[:7], p)
    from seams.itinerary import Plan

    ports = [(0, 1), (3, 2), (4, 5)] * 2
    p = Plan([(0, 0), (1, 0), (0, 1), (2, 0), (3, 0), (2, 1)], [0] * 6, [], True)
    with pytest.raises(ValueError, match="separate paths"):
        trace(ports, p)


@pytest.mark.parametrize("n,key", [(100, "rose"), (214, "extension"), (314, "field")])
def test_print_matches_the_rounded_drawing(n, key):
    raw = (FOLDER / f"cut-{n}.svg").read_bytes()
    item = json.loads((FOLDER / f"{key}.json").read_bytes())
    spec = item["cut_file"] if n != 214 else item["svg"]
    assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
    info = readback(raw.decode("utf-8"), n)
    assert info["seams"] == spec["seams"]
    assert abs(info["line_mm"] - spec["line_mm"]) < 1e-5
    art = ET.parse(FOLDER / f"print-{n}.svg").getroot()
    cut = ET.fromstring(raw)
    for k in ["width", "height", "viewBox"]:
        assert cut.get(k) == art.get(k)
    assert len(art.findall("{http://www.w3.org/2000/svg}use")) == {100: 7, 214: 12, 314: 19}[n]
