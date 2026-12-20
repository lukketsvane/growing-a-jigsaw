"""Monotonicity is checked on the actual exported cuts, including both widths."""

import numpy as np
import pytest
import shapely as sh

from seams.board import Board, Opening, audit
from seams.correction import conditions, improve, passed, read


def case(x, radius=2.2, reverse=False):
    a = sh.box(0.0, 20.0, 60.0, 50.0)
    b = sh.box(0.0, 0.0, 60.0, 20.0)
    axis = np.array([[x, 36.0], [x, 22.0]])
    notch = sh.box(x - 4.1, 18.0, x + 4.1, 40.0)
    slot = Opening(1, axis, radius, 60.0)
    targets = np.array([b, a.difference(notch)])
    windows = [slot]
    if reverse:
        windows.append(Opening(0, axis, radius, 60.0))
    return Board(np.array([b, a]), targets, windows, "xy", sh.box(0.0, 0.0, 60.0, 50.0))


@pytest.mark.parametrize("x", [8.0, 30.0, 52.0])
def test_one_exact_transfer_out_of_a_rectangle(x):
    board = case(x)
    f, info = improve(board, record=True)
    assert info["changed"] == info["added"] == 1 and not info["rollback"]
    assert info["moves"][0][:3] == (0, 1, 0)
    audit(f, board.domain)
    b = read(board, f)
    assert passed(np.array([1]), *conditions(b)).tolist() == [True]
    assert np.all(
        sh.equals(board.faces, [sh.box(0.0, 0.0, 60.0, 20.0), sh.box(0.0, 20.0, 60.0, 50.0)])
    )
    unchanged, more = improve(b)
    assert more["changed"] == 0 and np.all(sh.equals(unchanged, b.faces))


def test_conflicting_success_and_protected_pieces_are_never_sacrificed():
    for fixed, conflict in [((0,), False), ((1,), False), ((), True)]:
        board = case(30.0, reverse=conflict)
        f, info = improve(board, fixed=fixed, record=True)
        assert np.all(sh.equals(f, board.faces))
        assert not info["added"]
        if conflict:
            assert info["reasons"]["previous"] > 0


def test_a_large_size_change_can_be_disallowed():
    b = case(30.0)
    f, stats = improve(b, limit=0.001)
    assert np.all(sh.equals(f, b.faces)) and stats["added"] == 0
