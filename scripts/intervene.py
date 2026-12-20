"""Measure several placements of the same drawings with the same window identities.

For each training board record three alternatives before using any of their
outcomes. The first is contact packing alone. The second keeps the initial
assignment and applies a learned potential. The third changes the starting
orientations or centres and relaxes again. SVG tracing is part of the oracle.
"""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.inspection import roundtrip
from scripts.place_bench import design
from scripts.synthetic import library
from seams.competition import draw
from seams.metrics import allocation, width_mask
from seams.orient import rule
from seams.pack import pack
from seams.potential import Potential
from seams.predict import Field
from seams.siting import Value

BASE = 4_920_000
VERSION = 1


def score(layout, model):
    who = np.array([q.owner for q in layout.openings], int)
    n = len(layout.targets)
    try:
        board, _ = roundtrip(draw(layout, model))
        f, t = board.faces, layout.targets
        kept = sh.area(sh.intersection(f, t))
        ink = kept / sh.area(t)
        iou = kept / (sh.area(f) + sh.area(t) - kept)
        sound = width_mask(f)
        shares, _ = allocation(board)
        donor = shares.argmax(1)
        single = shares.max(1) >= 0.75
        success = single & (ink[who] >= 0.90) & sound[who] & sound[donor]
        return dict(
            error="", donor=donor, success=success, ink=ink, iou=iou, width=sound, shares=shares
        )
    except (ValueError, RuntimeError, sh.errors.GEOSException, FloatingPointError) as e:
        return dict(
            error=str(e),
            donor=np.full(len(who), -1, int),
            success=np.zeros(len(who), bool),
            ink=np.zeros(n),
            iou=np.zeros(n),
            width=np.zeros(n, bool),
            shares=np.zeros((len(who), n)),
        )


def alternatives(job, starter, potential, index):
    shapes, domain, count, seed, fixed = job
    rng = np.random.default_rng(6_870_000 + index)
    method = rng.choice(["random", "match", "value", "value", "value"])
    chosen = {}

    def first(jobs, area, centres, angles, upright, pitch):
        if method == "match":
            jobs, angles = rule("clear")(jobs, area, centres, angles, upright, pitch)
        elif method == "value":
            jobs, angles = starter(jobs, area, centres, angles, upright, pitch)
        chosen.update(jobs=jobs, angles=angles.copy())
        return jobs, angles

    def repeat(jobs, area, centres, angles, upright, pitch):
        return chosen["jobs"], chosen["angles"].copy()

    deviation = rng.uniform(0.10, 0.43)

    def change(jobs, area, centres, angles, upright, pitch):
        jobs, angles = repeat(jobs, area, centres, angles, upright, pitch)
        # A local motion can change the best packing even in upright-only mode.
        centres += rng.normal(0.0, 0.11 if upright else 0.045, centres.shape)
        if not upright:
            angles += rng.normal(0.0, deviation, len(angles))
        return jobs, angles

    def pose(init, refine=None):
        return pack(
            shapes, domain, count, seed, upright=fixed, steps=88, initial=init, refine=refine
        )

    potential.weight = float(rng.choice([0.017, 0.035, 0.05, 0.05, 0.075]))
    potential.log = float(rng.choice([0.0, 0.0, 0.35]))
    boards = [pose(first), pose(repeat, potential), pose(change, potential if index % 2 else None)]
    if not all(row.types == boards[0].types for row in boards):
        raise AssertionError("A label changed during the intervention")
    return boards, method, potential.weight, potential.log


def one(index, bank, lookup, net, starter, potential):
    seed = BASE + index
    job = design(bank, seed, 3)
    layouts, method, weight, log = alternatives(job, starter, potential, index)
    types = [lookup[id(job[0][i])] for i in layouts[0].types]
    owner = np.array([q.owner for q in layouts[0].openings], np.int16)
    records = [score(layout, net) for layout in layouts]
    series = {k: np.stack([r[k] for r in records]) for k in records[0]}
    return dict(
        seed=seed,
        types=types,
        owner=owner,
        pitch=np.sqrt(layouts[0].area / 9.0),
        fixed=job[-1],
        pose=np.stack([m.poses for m in layouts]),
        method=str(method),
        weight=weight,
        log=log,
        **series,
    )


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    with np.load(tmp, allow_pickle=False) as data:
        if not all(np.array_equal(payload[k], data[k]) for k in payload):
            raise OSError("Intervention record did not survive readback")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--starter", required=True, type=Path)
    parser.add_argument("--potential", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("work/interventions"))
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    identity = np.array(
        [
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.weights, args.starter, args.potential)
        ]
    )
    cv2.setNumThreads(1)
    bank = library("train")
    lookup = {id(item): i for i, item in enumerate(bank)}
    net = Field(args.weights)
    starter = Value(args.starter)
    potential = Potential(args.potential)
    total = flipped = errors = 0
    success = np.zeros(3, int)
    with threadpool_limits(limits=1):
        for j, index in enumerate(range(args.start, args.count, args.stride)):
            file = args.out / f"{index:06d}.npz"
            if not file.exists():
                result = one(index, bank, lookup, net, starter, potential)
                write(file, dict(identity=identity, version=VERSION, **result))
            with np.load(file, allow_pickle=False) as data:
                if (
                    int(data["seed"]) != BASE + index
                    or int(data["version"]) != VERSION
                    or not np.array_equal(data["identity"], identity)
                ):
                    raise ValueError(f"{file} belongs to another study")
                hits = data["success"]
                errors += int(np.sum(data["error"] != ""))
                success += hits.sum(1)
                total += hits.shape[1]
                flipped += np.sum(hits.any(0) != hits.all(0))
            if (j + 1) % 16 == 0 or j < 2 or index + args.stride >= args.count:
                print(index + 1, total, flipped, success.tolist(), "errors", errors, flush=True)


if __name__ == "__main__":
    main()
