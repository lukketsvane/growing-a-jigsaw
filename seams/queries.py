"""Fixed sets of up to sixteen counterfactual edits per opening."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .features import NAMES, heuristic

MAX_MOVES = 16


@dataclass
class Queries:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    seed: np.ndarray
    opening: np.ndarray

    def save(self, path):
        np.savez_compressed(path, **self.__dict__)

    def subset(self, mask):
        return Queries(*(z[mask] for z in self.__dict__.values()))


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return Queries(**dict(z))


def join(folder, split, limit=None):
    records = []
    folder = Path(folder)
    for path in sorted((folder/"labels"/split).glob("*.npz"))[:limit]:
        with np.load(path, allow_pickle=False) as labels, \
                np.load(folder/"features"/split/path.name, allow_pickle=False) as features:
            for field in ("size", "k", "digest"):
                if not np.array_equal(labels[field], features[field]):
                    raise ValueError(f"{path} candidate mismatch")
            y, x = labels["y"], features["x"]
            offset = 0
            for k, size in zip(labels["k"], labels["size"]):
                section = slice(offset, offset+size)
                records.append((int(path.stem), k, x[section], y[section]))
                offset += size
            if len(x) != offset or len(y) != offset:
                raise ValueError("Malformed query")
    n = len(records)
    x = np.zeros((n, MAX_MOVES, len(NAMES)), np.float32)
    y = np.zeros((n, MAX_MOVES, 5), np.float32)
    y[:, :, 0] = -1
    seed = np.zeros(n, np.int32)
    opening = np.zeros(n, np.int32)
    for i, (seed[i], opening[i], xi, yi) in enumerate(records):
        x[i, :len(xi)] = xi
        y[i, :len(yi)] = yi
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite features or targets")
    return Queries(x, y, y[:, :, 0] >= 0, seed, opening)


def orders(q, method):
    x = q.x.reshape(-1, q.x.shape[-1])
    if method == "first":
        return np.zeros_like(q.y[:, :, 0])
    if method == "proxy":
        return heuristic(x).reshape(q.valid.shape)
    if method == "oracle":
        return q.y[:, :, 1].astype(float) + 1e-8*(q.y[:, :, 0] == 0)
    if method == "random":
        return np.random.default_rng(74471).random(q.valid.shape)
    if method == "thin":
        return -q.x[:, :, 43]
    return method(x).reshape(q.valid.shape)


def choices(q, priority, budget=1):
    """Pick the first passing option in rank order, with at most budget trials."""
    idx = np.argsort(-np.where(q.valid, priority, -np.inf), axis=1, kind="stable")[:, :budget]
    rows = np.arange(len(idx))
    ok = q.y[rows[:, None], idx, 0] == 0
    position = np.argmax(ok, axis=1)
    chosen = idx[rows, position]
    accepted = q.y[rows, chosen, 0] == 0
    inspections = np.where(accepted, position+1, np.minimum(budget, q.valid.sum(1)))
    return chosen, accepted, inspections


def board_metrics(q, priority, budget=1):
    chosen, accepted, inspections = choices(q, priority, budget)
    actual = q.y[np.arange(len(chosen)), chosen]
    result = []
    for seed in np.unique(q.seed):
        ix = q.seed == seed
        ok = ix & accepted
        result.append(dict(seed=int(seed), queries=int(ix.sum()), options=int(q.valid[ix].sum()),
                           accept=float(accepted[ix].mean()), value=float(actual[ix, 1].mean()),
                           checked=float(inspections[ix].mean()), successes=int(ok.sum()),
                           total=float(actual[ix, 1].sum()), empty=int((q.valid[ix].sum(1)==0).sum())))
    return result


def metric(q, priority, budget=1):
    return float(np.mean([m["value"] for m in board_metrics(q, priority, budget)]))
