"""Replay each observed action, verify the packing and cache refined poses.

There is no need to run the allocator a second time. This recovers only
the geometry upstream of the recorded SVG outcomes.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.place_bench import design
from scripts.synthetic import library
from seams.pack import pack


def replay(bank, record):
    seed = int(record["seed"])
    side = int(record["side"])
    shapes, domain, n, _, upright = design(bank, seed, side)
    if upright != bool(record["fixed"]) or not np.isclose(domain.bounds[-1], float(record["span"])):
        raise ValueError(f"{seed} belongs to another data version")
    jobs = [bank[i] for i in record["types"]]

    def recorded(shapes, domain, sites, angles, upright, pitch):
        if not np.allclose(sites, record["sites"], rtol=0.0, atol=1.0e-10):
            raise ValueError("Placement sites differ from the observation")
        return jobs, record["angles"]

    layout = pack(shapes, domain, n, seed, upright=upright, steps=88, initial=recorded)
    if abs(layout.coverage - record["coverage"]) > 1e-8:
        raise ValueError(f"{seed} changed coverage during replay")
    if not np.array_equal(record["owner"], [g.owner for g in layout.openings]):
        raise ValueError("Changed opportunity count or order")
    return layout.poses


def run(folder, count, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    bank = library("train")
    stages = []
    for i in range(count):
        with np.load(folder / f"{i:06d}.npz", allow_pickle=False) as z:
            r = {k: z[k] for k in z.files}
        if int(r["seed"]) != 3910000 + i:
            raise ValueError("Action index mismatch")
        stages.append(replay(bank, r))
        if (i + 1) % 64 == 0 or i + 1 == count:
            temp = destination.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.save(stream, np.stack(stages))
            temp.replace(destination)
            print(i + 1, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("work/value"))
    p.add_argument("--output", type=Path, default=Path("work/refined.npy"))
    p.add_argument("--count", type=int, default=2048)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        run(args.source, args.count, args.output)
