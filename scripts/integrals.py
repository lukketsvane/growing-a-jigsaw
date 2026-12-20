"""Integrate training marks in physical coordinates on the score lattice.

This script uses the input silhouettes alone. There is no finished puzzle or
teacher allocation. The mark area remains in the denominator outside the frame.
"""

import argparse
from pathlib import Path

import numpy as np
import shapely as sh

from scripts.synthetic import read_layout
from seams.board import masks


def fractions(shape, size, dx):
    """Sparse exact overlap with square pixels, apart from GEOS round-off."""
    if shape.is_empty:
        return np.empty(0, np.int32), np.empty(0)
    x0, y0, x1, y1 = np.array(shape.bounds) / dx
    lo = np.maximum([0, 0], np.floor([x0, y0]).astype(int))
    hi = np.minimum([size, size], np.ceil([x1, y1]).astype(int))
    if (hi <= lo).any():
        return np.empty(0, np.int32), np.empty(0)
    y, x = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
    x, y = x.ravel(), y.ravel()
    cells = sh.box(x * dx, y * dx, (x + 1) * dx, (y + 1) * dx)
    sh.prepare(shape)
    cover = sh.covers(shape, cells)
    cut = (~cover) & sh.intersects(shape, cells)
    area = cover.astype(float)
    area[cut] = sh.area(sh.intersection(cells[cut], shape)) / dx**2
    keep = area > 1.0e-12
    return (y * size + x)[keep], np.clip(area[keep], 0.0, 1.0)


def encode(layout, size):
    x, y, w, h = layout.domain.bounds
    if x or y or w != h or not layout.domain.equals(sh.box(0.0, 0.0, w, h)):
        raise ValueError("This training cache expects square boards at the origin")
    dx = w / size
    ink = np.zeros((len(layout.targets), size * size), np.uint8)
    for i, shape in enumerate(layout.targets):
        ids, coverage = fractions(shape, size, dx)
        ink[i, ids] = np.rint(coverage * 255).astype(np.uint8)
    window, total = masks(layout)
    rows = []
    for opening, a, s in zip(layout.openings, window, total):
        ids, coverage = fractions(a, size, dx)
        weights = coverage * (dx**2 / s)
        if abs(weights.sum() - a.area / s) > 1.0e-7:
            raise ValueError("Mark integral failed")
        rows.append((opening.owner, ids, weights))
    return ink.reshape(-1, size, size), rows


def build(root, key):
    files = sorted((root / "packs" / key).glob("*.npz"))
    target = root / "tensors" / key
    x = np.load(target / "views.npy", mmap_mode="r")
    m, n, _, h, w = x.shape
    if len(files) != m or h != w:
        raise ValueError("Cache and pack populations differ")
    ink = np.lib.format.open_memmap(
        target / "ink.npy", mode="w+", dtype=np.uint8, shape=(m, n, h, w)
    )
    entries = []
    for b, f in enumerate(files):
        ink[b], row = encode(read_layout(f), h)
        entries.append(row)
        if b % 32 == 31:
            print(key, b + 1, m, flush=True)
    ink.flush()
    k = max(1, max(map(len, entries)))
    cap = max([1] + [len(v) for group in entries for _, v, _ in group])
    owner = np.full((m, k), -1, np.int32)
    ids = np.zeros((m, k, cap), np.int32)
    mass = np.zeros((m, k, cap), np.float32)
    for b, group in enumerate(entries):
        for j, (p, where, a) in enumerate(group):
            owner[b, j] = p
            ids[b, j, : len(where)] = where
            mass[b, j, : len(where)] = a
    np.savez(target / "integrals.npz", owner=owner, ids=ids, mass=mass)
    print(key, ids.shape, int((owner >= 0).sum()), float(mass.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--sets", nargs="+", default=["valid-3", "train-3"])
    args = parser.parse_args()
    for key in args.sets:
        build(args.root, key)
