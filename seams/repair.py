"""Sequentially propose, rank and validate. No move can bypass the guard."""
from collections import Counter
import numpy as np
from .board import scores, audit
from .features import describe, heuristic
from .guard import State, Limits
from .model import Ranker


def repair(board, ranker=None, budget=3, limits=Limits(), record=None, anchors=()):
    if budget < 1:
        raise ValueError("Check at least one proposal")
    if ranker is None:
        ranker = Ranker()
    state = State(board, limits)
    first = state.clear.copy()
    stats = Counter()
    for k in np.flatnonzero(first < limits.fraction):
        if state.clear[k] >= limits.fraction:
            continue
        if state.owners[k] in anchors:
            continue
        stats["queries"] += 1
        moves = [m for m in state.candidates(k) if m.receiver not in anchors]
        stats["moves"] += len(moves)
        if not moves:
            continue
        if ranker == "first":
            ix = np.arange(len(moves))
        else:
            features = describe(state, k, moves)
            quality = heuristic(features) if ranker == "proxy" else ranker(features)
            ix = np.argsort(-quality, kind="stable")
        for idx in ix[:budget]:
            option = moves[idx]
            verdict = state.verify(k, option)
            stats["checks"] += 1
            stats[verdict.reason] += 1
            if verdict.ok:
                if record is not None:
                    record(k, state, option, verdict)
                state.commit(option, verdict)
                break
    audit(state.faces, board.domain)
    clear, _, overlap = scores(board, state.faces)
    if np.any((first >= limits.fraction) & (clear < limits.fraction)):
        raise ValueError("Unexpected loss on replay")
    if np.any(overlap < state.initial_iou - limits.loss - 1e-8):
        raise ValueError("Unexpected overlap loss on replay")
    return state.faces, dict(stats)
