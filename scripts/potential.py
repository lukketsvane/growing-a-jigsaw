"""Learn a geometric placement energy from complete SVG responses."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.placement import fit
from scripts.synthetic import library
from seams.potential import Probes


def observe(bank, pose, record):
    jobs = [bank[j] for j in record["types"]]
    n = len(jobs)
    side = int(record["side"])
    signals = Probes(jobs, (0.0, 0.0, side, side), float(record["span"]) / side)
    ids = signals.slot
    if not np.array_equal(ids, record["owner"]):
        raise ValueError("Inconsistent gap order")
    if len(ids) == 0:
        return None
    x, _ = signals.features(pose)
    y = np.column_stack(
        [record["success"], record["ink"][ids] >= 0.90, record["iou"][ids], record["sound"][ids]]
    )
    weight = np.full_like(y, 1.0 / len(ids))
    weight[:, 1:] = (1.0 / (n * np.bincount(ids)[ids]))[:, None]
    return x, y, weight


def matrix(archive, poses, destination, expected):
    resp = library("train")
    stages = np.load(poses, allow_pickle=False)
    xx = []
    key = []
    expect = hashlib.sha256(expected.read_bytes()).hexdigest() if expected else None
    for i, pose in enumerate(stages):
        with np.load(archive / f"{i:06d}.npz", allow_pickle=False) as z:
            r = {k: z[k] for k in z.files}
        if int(r["seed"]) != 3910000 + i or (expect and str(r["checkpoint"]) != expect):
            raise ValueError("Observations come from another allocator or series")
        a = observe(resp, pose, r)
        if a is not None:
            xx.append(a)
            key.extend([i] * len(a[0]))
        if i % 256 == 255:
            print(i + 1, len(stages), flush=True)
    x, y, w = [np.concatenate(z).astype(np.float32) for z in zip(*xx)]
    print("assembled", x.shape, "layouts", len(stages), flush=True)
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("wb") as stream:
        np.savez(stream, x=x, y=y, w=w, key=np.array(key))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("work/value"))
    p.add_argument("--poses", type=Path, default=Path("work/refined.npy"))
    p.add_argument("--cache", type=Path, default=Path("work/probes.npz"))
    p.add_argument("--out", type=Path, default=Path("work/potential"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--make", action="store_true")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[1441])
    p.add_argument("--nets", nargs="+", default=["0x1", "1x32", "2x64", "3x96"])
    p.add_argument("--split", type=int, default=1792)
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        if a.make:
            matrix(a.source, a.poses, a.cache, a.checkpoint)
        for seed in a.seeds:
            for cfg in a.nets:
                depth, width = map(int, cfg.split("x"))
                fit(a.cache, a.out, width, depth, a.steps, seed, a.device, a.split)


if __name__ == "__main__":
    main()
