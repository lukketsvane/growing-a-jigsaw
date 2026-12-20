"""Input-only manifest for the allocation and placement experiments.

Every method sees the same multiplicities and marked windows. Generating
the manifest needs neither a neural model nor an output partition.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.place_bench import design
from scripts.synthetic import library
from seams.shapes import read_shapes

ROOT = Path(__file__).resolve().parents[1]
ROCK = ROOT / "data" / "rock"

# First seed, sheet count, side (the number of parts is its square).
SETS = {
    "fixed9": (720000, 120, 3),
    "scale36": (721000, 36, 6),
    "scale100": (722000, 24, 10),
    "one9": (723000, 40, 3),
    "mix100": (724000, 16, 10),
    "coast36": (725000, 16, 6),
}


@lru_cache(maxsize=1)
def transfer():
    roles = json.loads((ROCK / "roles.json").read_text())
    ids = roles["transfer"]
    rows = {
        int(r["id"]): r
        for r in csv.DictReader((ROCK / "sources.csv").read_text(encoding="utf-8-sig").splitlines())
    }
    if (
        len(ids) != 40
        or len(set(ids)) != len(ids)
        or set(roles["gallery"]) & set(ids)
        or set(ids) | set(roles["gallery"]) != set(rows)
    ):
        raise ValueError("Invalid shape split")
    bank = []
    for i in ids:
        path = ROOT / rows[i]["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != rows[i]["file_sha256"]:
            raise ValueError(f"Incorrect source bytes for {path.name}")
        (shape,) = read_shapes([path])
        bank.append(replace(shape, name=chr(0x410 + i)))
    return tuple(bank)


@lru_cache(maxsize=1)
def procedural():
    return library("holdout")


def coast(seed):
    """Smooth nonconvex boundaries. Keep the area of a seven-inch square."""
    theta = np.linspace(0, 2 * np.pi, 257)[:-1]
    rng = np.random.default_rng(seed + 50000)
    phi, psi, chi = rng.uniform(-np.pi, np.pi, 3)
    r = (
        1.0
        + 0.18 * np.sin(3 * theta + phi)
        + 0.09 * np.cos(5 * theta + psi)
        + 0.045 * np.sin(9 * theta + chi)
    )
    v = np.stack([r * np.cos(theta) * 1.17, r * np.sin(theta)], axis=-1)
    v -= v.min(0)
    return sh.Polygon(v * (177.8 / np.sqrt(sh.Polygon(v).area)))


def cases(names=None):
    for group in names if names is not None else SETS:
        start, size, _ = SETS[group]
        for seed in range(start, start + size):
            yield group, seed


def job(group, seed):
    start, size, side = SETS[group]
    if not start <= seed < start + size:
        raise ValueError("Wrong seed range")
    if group == "one9":
        return [transfer()[seed - start]], sh.box(0, 0, 91.44, 91.44), 9, seed, False
    if group == "mix100":
        bank = transfer()
        # Every four sheets use the entire bank once, in a fresh permutation.
        k = seed - start
        rnd = np.random.default_rng(start + k // 4)
        order = rnd.permutation(len(bank))
        source = [bank[order[(k * 10 + i) % len(bank)]] for i in range(10)]
        return source, sh.box(0, 0, 304.8, 304.8), 100, seed, bool(k // 4 % 2)
    shapes, domain, n, seed, upright = design(procedural(), seed, side)
    if group == "coast36":
        domain = coast(seed)
    return shapes, domain, n, seed, bool(upright)


def record(group, seed):
    shapes, domain, n, seed, upright = job(group, seed)
    ids = [ord(s.name) - 0x410 for s in shapes]
    counts = [n // len(shapes) + int(i < n % len(shapes)) for i in range(len(shapes))]
    probes = [len(t.slots) for t in shapes]
    return dict(
        group=group,
        seed=seed,
        n=n,
        upright=upright,
        pitch_mm=float(np.sqrt(domain.area / n)),
        perimeter_sha256=hashlib.sha256(domain.wkb).hexdigest(),
        ids=ids,
        counts=counts,
        probes=probes,
        gaps=sum(a * b for a, b in zip(counts, probes)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        maps = [record(group, seed) for group, seed in cases(args.sets)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for item in maps:
            out.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
    for group in args.sets:
        rows = [r for r in maps if r["group"] == group]
        print(
            group,
            len(rows),
            sum(r["gaps"] for r in rows),
            "no windows",
            [r["seed"] for r in rows if not r["gaps"]],
        )


if __name__ == "__main__":
    main()
