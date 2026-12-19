"""Reference outcomes for every proposal on a frozen input partition."""
import hashlib
from pathlib import Path
import numpy as np
from .board import load
from .guard import State

REASONS = ("pass", "topology", "miss", "collateral", "fidelity", "width")


def outcome(state, k, move):
    v = state.verify(k, move)
    if not v.ok:
        return [REASONS.index(v.reason), 0., 0., 0., 0.]
    change = v.iou - state.initial_iou[[move.owner, move.receiver]]
    worst = max(0., -change.min())
    score = np.clip(1.-worst/state.limits.loss, 0., 1.)
    return [0, score, *change, v.clear[1][v.clear[0] == k][0]]


def fingerprint(proposals):
    h = hashlib.sha256()
    for m in proposals:
        h.update(np.asarray([m.owner, m.receiver, len(m.arc)], dtype="<i4").tobytes())
        h.update(np.rint(m.arc*1e6).astype("<i8").tobytes())
    return h.hexdigest()


def groups(state):
    for k in np.flatnonzero(state.clear < state.limits.fraction):
        yield int(k), state.candidates(k)


def label(path, dest):
    state = State(load(path))
    ids, digests, targets, count = [], [], [], []
    for k, moves in groups(state):
        ids.append(k)
        count.append(len(moves))
        digests.append(fingerprint(moves))
        targets.extend(outcome(state, k, m) for m in moves)
    y = np.asarray(targets, dtype=np.float64).reshape(-1, 5)
    np.savez_compressed(dest, k=ids, size=count, digest=digests, y=y,
                        sha=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return len(ids), len(y), int((y[:, 0] == 0).sum())
