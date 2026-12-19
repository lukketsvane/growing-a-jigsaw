"""Materialize independent training queries, preserving empty candidate sets."""
import numpy as np
from .board import load
from .features import describe
from .labels import groups, fingerprint
from .guard import State


def features(source, dest):
    state = State(load(source))
    ids, digests, arrays = [], [], []
    for k, moves in groups(state):
        ids.append(k)
        digests.append(fingerprint(moves))
        arrays.append(describe(state, k, moves))
    np.savez_compressed(dest, k=ids, size=[len(x) for x in arrays], digest=digests,
                        x=np.concatenate(arrays))
    return len(ids), sum(len(x) for x in arrays)
