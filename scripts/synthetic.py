"""Generate unlabelled packs. No completed puzzles or artist files are inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import argparse
import os
import numpy as np
import cv2
import shapely as sh
from seams.shapes import template
from seams.pack import Layout, pack
from seams.board import Opening, coordinates

# The library and the layouts are disjoint between splits.
LIBRARY = {"train": (98011, 192), "valid": (20441, 48), "holdout": (33487, 72)}
BASE = {"train": 920000, "valid": 820000, "holdout": 720000}


def shape(seed, name):
    """Union of thick open strokes with variable end radii."""
    rng = np.random.default_rng(seed)
    mode = rng.integers(10)
    sticks = []

    def stroke(points, radius):
        sticks.append(sh.buffer(sh.LineString(points), radius, quad_segs=5))

    def knob(x, r):
        sticks.append(sh.buffer(sh.Point(x), r, quad_segs=6))

    if mode < 4:
        # Radial branches with tips swept together or independently.
        n = rng.integers(3, 8)
        phase = rng.uniform(-.7, .7)
        for t in (np.arange(n)+rng.uniform(-.14, .14, n))*2*np.pi/n:
            b = t + phase + rng.uniform(-.35, .35)
            p = rng.uniform(.32, .61)*np.array([np.cos(t), np.sin(t)])
            q = p+rng.uniform(.28, .65)*np.array([np.cos(b), np.sin(b)])
            d = rng.uniform(.10, .215)
            stroke([(0, 0), p, q], d)
            if rng.random() < .32:
                knob(q, d*rng.uniform(1., 1.65))
        knob((0, 0), rng.uniform(.26, .53))
    elif mode < 7:
        # Strokes along a spine. Consecutive slots can share a hull edge.
        n = rng.integers(2, 6)
        root = np.linspace(-.88, .88, n)
        delta = rng.uniform(-.25, .25)
        stroke([(-.96, 0.), (.96, 0.)], rng.uniform(.11, .26))
        for x in root:
            sign = (-1 if rng.random() < .35 and mode > 4 else 1)
            y = sign*rng.uniform(.36, 1.23)
            dx = delta+rng.uniform(-.12, .12)
            r = rng.uniform(.083, .175)
            stroke([(x, 0), (x+.45*dx, .57*y), (x+dx, y)], r)
            if rng.random() < .31:
                knob((x+dx, y), r*1.35)
    elif mode < 9:
        # Curved crescents and hooks.
        phi = np.linspace(0, rng.uniform(.67, 1.63)*np.pi, 16)
        p = np.column_stack((np.cos(phi), np.sin(phi)))
        stroke(p, rng.uniform(.19, .45))
        if rng.random() < .72:
            i = rng.integers(4, 12)
            stroke([p[i], p[i]*rng.uniform(1.48, 2.4)], rng.uniform(.18, .32))
    else:
        # Nearly convex controls.
        x = rng.uniform(-1., 1., size=(6, 2))
        sticks.append(sh.convex_hull(sh.MultiPoint(x)))
    fused = sh.union_all(sticks)
    p = sh.Polygon(fused.exterior)
    p = p.buffer(.038, quad_segs=3).buffer(-.038, quad_segs=3).simplify(.009)
    stretch = rng.uniform(.7, 1.38)
    p = sh.Polygon(coordinates(p)*[1., stretch])
    return template(p, name)


def library(split):
    seed, count = LIBRARY[split]
    # Use a printable single symbol per part. The network never sees it.
    return [shape(seed+i, chr(0x410+i)) for i in range(count)]


def save_layout(path, layout):
    contours = [coordinates(p) for p in layout.targets]
    slots = layout.openings
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, xy=np.concatenate(contours),
                        ix=np.cumsum([len(x) for x in contours])[:-1],
                        owners=np.array([p.owner for p in slots], dtype=np.int32),
                        axes=np.array([p.path for p in slots]).reshape(-1, 2, 2),
                        sizes=np.array([[p.radius, p.height] for p in slots]).reshape(-1, 2),
                        names=layout.names, frame=np.frombuffer(layout.domain.wkb, np.uint8),
                        centers=layout.centers, coverage=layout.coverage)


def read_layout(path):
    with np.load(path, allow_pickle=False) as z:
        faces = np.array([sh.Polygon(a) for a in np.split(z["xy"], z["ix"])], dtype=object)
        ops = [Opening(int(i), p, r, h) for i, p, (r, h) in zip(z["owners"], z["axes"], z["sizes"])]
        frame = sh.from_wkb(z["frame"].tobytes())
        return Layout(faces, ops, str(z["names"]), frame, z["centers"], frame.area,
                      float(z["coverage"]))


def setup(split):
    global bank
    cv2.setNumThreads(1)
    bank = library(split)


def one(job):
    file, seed, side, steps = job
    if file.exists():
        return
    rng = np.random.default_rng(seed)
    count = side*side
    kinds = rng.choice([1, 2, 3, 5, count, count])
    selection = rng.choice(len(bank), size=min(kinds, len(bank), count), replace=False)
    span = rng.uniform(19., 39.)*side
    layout = pack([bank[j] for j in selection], sh.box(0, 0, span, span),
                  count, seed, upright=(rng.random() < .13), steps=steps)
    save_layout(file, layout)
    if seed % 16 == 0:
        print(seed, len(layout.openings), round(layout.coverage, 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/packs"))
    parser.add_argument("--split", choices=LIBRARY, default="train")
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--steps", type=int, default=88)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    base = BASE[args.split]
    folder = args.out / f"{args.split}-{args.side}"
    jobs = [(folder/f"{i}.npz", i, args.side, args.steps) for i in range(base, base+args.count)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=setup, initargs=(args.split,)) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
