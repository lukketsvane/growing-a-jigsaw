"""Collect outcome supervision for the optional pre-placement value function.

Only the training shape library contributes examples. The poses have their
own seed range. The allocator is frozen. The recorded response is measured
after packing, projection and a complete SVG round trip.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.inspection import roundtrip
from scripts.per_gap import vector
from scripts.synthetic import library
from seams.competition import draw
from seams.orient import rule
from seams.pack import pack
from seams.predict import Field


def worker(checkpoint):
    global bank, lookup, net, checksum
    threadpool_limits(limits=1)
    cv2.setNumThreads(1)
    bank = library("train")
    lookup = {id(v): i for i, v in enumerate(bank)}
    net = Field(checkpoint)
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def instance(index, side=3):
    seed = 3910000 + index
    rng = np.random.default_rng(seed)
    n = side * side
    k = rng.choice([1, 2, 3, 5, n, n])
    selected = rng.choice(len(bank), size=min(k, len(bank), n), replace=False)
    span = rng.uniform(19.0, 39.0) * side
    fixed = rng.random() < 0.13
    # Mix unstructured and purposeful actions to avoid coverage limited
    # to the current best policy. A small subset of assignments is jittered.
    method = str(rng.choice(["random", "random", "random", "matching", "clear", "next"]))

    def observe(jobs, region, centres, angles, upright, length):
        if method != "random":
            jobs, angles = rule(method)(jobs, region, centres, angles, upright, length)
            if not upright and rng.random() < 0.5:
                angles = angles + rng.normal(0.0, 0.21, n)
        data["types"] = np.array([lookup[id(s)] for s in jobs])
        data["sites"] = centres
        data["angles"] = angles
        return jobs, angles

    data = dict(seed=seed, side=side, fixed=fixed, method=method, span=span, checkpoint=checksum)
    shapes = [bank[i] for i in selected]
    layout = pack(
        shapes, sh.box(0.0, 0.0, span, span), n, seed, upright=fixed, steps=88, initial=observe
    )
    a = np.array([o.owner for o in layout.openings], int)
    data.update(owner=a, coverage=layout.coverage)
    try:
        board, _ = roundtrip(draw(layout, net))
        ink, shares, own, after, sound = vector(board)
        donor = shares.argmax(1)
        single = shares.max(1) >= 0.75
        success = single & (ink[a] >= 0.90) & sound[a] & sound[donor]
        iou = sh.area(sh.intersection(board.faces, layout.targets)) / sh.area(
            sh.union(board.faces, layout.targets)
        )
        data.update(success=success, single=single, ink=ink, sound=sound, iou=iou, error="")
    except (ValueError, sh.errors.GEOSException) as e:
        data.update(
            success=np.zeros(len(a), bool),
            single=np.zeros(len(a), bool),
            ink=np.zeros(n),
            sound=np.zeros(n, bool),
            iou=np.zeros(n),
            error=str(e),
        )
    return data


def write(job):
    index, side, out = job
    name = out / f"{index:06d}.npz"
    if not name.exists():
        r = instance(index, side)
        buffer = name.with_suffix(".tmp")
        with buffer.open("wb") as stream:
            np.savez(stream, **r)
        buffer.replace(name)
    with np.load(name, allow_pickle=False) as z:
        if str(z["checkpoint"]) != checksum or int(z["side"]) != side:
            raise ValueError(f"{name} already contains different training conditions")
        return len(z["owner"]), int(z["success"].sum()), int(bool(str(z["error"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/value"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [(i, args.side, args.out) for i in range(args.start, args.start + args.count)]
    with ProcessPoolExecutor(
        max_workers=args.jobs, initializer=worker, initargs=(args.checkpoint,)
    ) as pool:
        seen = np.zeros(3, int)
        for k, r in enumerate(pool.map(write, jobs)):
            seen += r
            if (k + 1) % 32 == 0 or k == 0 or k + 1 == len(jobs):
                print(
                    k + 1, len(jobs), "windows, successes, failed boards", seen.tolist(), flush=True
                )


if __name__ == "__main__":
    main()
