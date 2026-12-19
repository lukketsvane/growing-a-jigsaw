"""Cross-check the analytic bearings and the all-subsets reduction."""
from itertools import combinations
import numpy as np
import pytest
import shapely as sh
from shapely.affinity import translate
from seams.slide import assess, contacts, free_group, intervals, outlines


def keyed():
    # A T widening inside its socket. A straight pull catches the shoulders.
    mortise = sh.box(0, 0, 12, 22)
    a = sh.union_all([mortise, sh.box(10, 9, 18, 13), sh.box(16, 5, 21, 17)])
    b = sh.box(0, 0, 30, 22).difference(a)
    return np.array([a, b])


def test_sweep():
    pair = keyed()
    r = assess(pair, travel=(.20, .5))
    assert r[.20]["open_degrees"] == pytest.approx(360.)
    assert r[.5]["blocked"] == 1
    assert r[.5]["all_groups"]
    assert assess(pair, step=.33)[.5]["all_groups"]
    blocks = np.array([sh.box(0, 0, 10, 10), sh.box(10, 0, 20, 10)])
    assert assess(blocks)[.5]["open_degrees"] == pytest.approx(360.)
    # Two pieces that lock together can still move as a group.
    third = sh.box(30., 0, 34, 22)
    three = assess(np.append(pair, third))[.5]
    assert three["blocked"] == 1 and not three["all_groups"]
    assert three["participants"] == 2


def test_invalid_width():
    with pytest.raises(ValueError):
        assess([sh.box(0, 0, .1, 1), sh.box(.1, 0, 1, 1)])
    with pytest.raises(ValueError):
        assess(keyed(), kerf=0.)


def test_contact_intervals_against_swept_polygons():
    # The second polygon meets some, but not every, direction.
    a = sh.Polygon([(0., 0.), (5., .3), (4.7, 3.2), (5., 6.), (0., 6.)])
    b = sh.Polygon([(5.15, .3), (9., 0.), (10., 4.), (5.5, 5.), (5.1, 3.1)])
    post, parts = outlines([a, b], .25)
    p = sh.get_coordinates(post[0])
    travel = .89
    hit = intervals(contacts(*parts, travel), travel)
    assert len(hit)
    for angle in np.linspace(.003, 2*np.pi, 111):
        d = travel*np.array([np.cos(angle), np.sin(angle)])
        swept = sh.polygons(np.stack([p[:-1], p[1:], p[1:]+d, p[:-1]+d], 1))
        actual = (sh.intersects(swept, post[1]).any() or
                  translate(post[0], *d).intersects(post[1]))
        assert actual == any(lo <= angle <= hi for lo, hi in hit)


def test_subset_oracle():
    rng = np.random.default_rng(655)
    for n in range(2, 8):
        for _ in range(40):
            a, b = np.where(rng.random((n, n)) < rng.uniform(.0, 1.))
            edges = list(zip(a.tolist(), b.tolist()))
            witness = free_group(n, a.tolist(), b.tolist())
            oracle = [group for k in range(1, n)
                      for group in combinations(range(n), k)
                      if not any(i in group and j not in group for i, j in edges)]
            assert bool(witness) == bool(oracle)
            if oracle:
                assert tuple(witness) in oracle
