"""Grow a nested jigsaw. One coordinate system serves every level of detail."""

import csv
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from seams.anchors import even_points
from seams.board import coordinates, save
from seams.branches import branch
from seams.competition import Field
from seams.drawing import export_svg, readback
from seams.metrics import width_mask
from seams.pack import _Boundary, pack
from seams.shapes import read_shapes

ROOT = Path(__file__).resolve().parents[1]
ROCK = ROOT / "data" / "rock"
SOURCES = {
    int(row["id"]): row
    for row in csv.DictReader((ROCK / "sources.csv").read_text(encoding="utf-8-sig").splitlines())
}
IDS = json.loads((ROCK / "roles.json").read_text())["gallery"]


@lru_cache(maxsize=32)
def art(idx):
    if idx not in IDS:
        raise ValueError(f"{idx} is outside the illustration split")
    (shape,) = read_shapes([ROOT / SOURCES[idx]["file"]])
    return replace(shape, name=chr(65 + IDS.index(idx)))


def outline(idx, longest, blur=2.1):
    p = art(idx).polygon
    v = coordinates(p)
    v = (v - v.min(0)) * longest / np.ptp(v, axis=0).max()
    v, ds = even_points(sh.Polygon(v), 0.75)
    v = gaussian_filter1d(v, blur / ds, axis=0, mode="wrap")
    v = (v - v.min(0)) * longest / np.ptp(v, axis=0).max()
    return sh.Polygon(v).simplify(0.05)


def inset(domain, idx, guess, padding=24, blur=2.4, tilt=12.0):
    """Fit the largest interior landmark that leaves room for the surrounding band."""
    wall = _Boundary(domain, 1)
    raw = outline(idx, 300, blur)
    v = coordinates(raw)
    v = (v - 0.5 * (v.min(0) + v.max(0))) / 300.0

    def transform(x):
        a, b, d, t = x
        c, s = np.cos(t), np.sin(t)
        return (v @ np.array([[c, s], [-s, c]])) * d + [a, b]

    def objective(x):
        z = transform(x)
        _, _, gap = wall.residual(z, np.full(len(z), padding))
        return -x[2] + 3.0 * np.sum(gap**2)

    a = np.radians(tilt)
    x0 = np.asarray(guess, dtype=float)
    res = minimize(
        objective,
        x0,
        bounds=[(0, None), (0, None), (40, None), (-a, a)],
        method="Powell",
        options={"maxiter": 75},
    )
    x = minimize(
        objective,
        res.x,
        bounds=[(0, None), (0, None), (40, None), (-a, a)],
        method="L-BFGS-B",
        options={"maxiter": 100},
    ).x
    p = sh.Polygon(transform(x))
    if not domain.contains(p):
        raise ValueError(f"Inner landmark exits the silhouette {x}")
    return p


def herd(length=568, margin=29):
    outer = outline(38, length, 3.8)
    ship = inset(outer, 10, (0.38 * length, 0.635 * length, 0.52 * length, 0), margin, 3.8)
    return outer, ship


def build(a):
    from seams.nesting import compose

    outer, ship = herd(a.length, a.margin)
    n, m = a.pieces - a.ship, a.ship
    print(
        "area",
        outer.area,
        ship.area,
        "nominal pitch",
        np.sqrt((outer.area - ship.area) / n),
        np.sqrt(ship.area / m),
    )
    shapes = [art(i) for i in [34, 37, 38, 39, 41, 20, 26, 31, 9, 10, 14, 5]]
    crew = [art(i) for i in [31, 20, 26]]
    sea = outer.difference(ship)
    fixed = []
    a0 = a1 = []
    if a.placed:
        from .herd import BODY, CREW, fit

        sea, a0 = fit(sea, BODY, a.length / 568)
        ship, a1 = fit(ship, CREW, a.length / 568, 6.8)
        print("held", len(a0), len(a1))
        fixed = [(0, p, t) for p, t in a0] + [(1, p, t) for p, t in a1]
    layouts = [
        pack(shapes, sea, n - len(a0), a.seed, upright=a.upright, steps=96),
        pack(crew, ship, m - len(a1), a.seed + 743, upright=True, steps=98),
    ]
    print("covered", *[x.coverage for x in layouts])
    net = Field(a.weights)
    board, g, pins = compose(
        layouts,
        net,
        ([0, 0] if a.placed else [n // 4, m // 3]),
        a.resolution,
        a.neck,
        a.diameter,
        fixed=fixed,
    )
    return board, g, pins


def output(board, g, pins, folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    save(board, folder / (name + ".npz"))
    svg = export_svg(board)
    info = readback(svg, len(g))
    print(name, info)
    (folder / (name + ".svg")).write_text(svg, encoding="utf-8")
    data = dict(
        groups=g.tolist(), protected=list(pins), sources=[IDS[ord(c) - 65] for c in board.names]
    )
    (folder / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
    for k in np.unique(g):
        ix = np.flatnonzero(g == k)
        f = board.faces[ix]
        o = sh.coverage_union_all(f)
        strong = width_mask(f)
        print(
            k,
            "area",
            round(o.area),
            "holes",
            sh.get_num_interior_rings(o),
            "components",
            sh.get_num_geometries(o),
            "anchors",
            len(set(pins) & set(ix)),
            "below width",
            ix[~strong].tolist(),
        )


def innsegling(folder, weights=ROOT / "weights" / "both-easy-1441.npz"):
    """Rebuild the illustrated edition from the 12 gallery drawings."""
    from argparse import Namespace

    from seams.fasten import close_contacts
    from seams.relax import relax
    from seams.witness import repair

    a = Namespace(
        length=568.0,
        margin=29.0,
        pieces=314,
        ship=42,
        placed=True,
        upright=False,
        seed=41,
        resolution=3.45,
        neck=2.06,
        diameter=4.8,
        weights=weights,
    )
    board, g, pins = build(a)
    f, domain = relax(board.faces, 4.35, 18, 0.63, 0.24)
    board = replace(board, faces=f, domain=domain)
    f, details = close_contacts(board, g, pins, seed=41, effort=7, maximum=3)
    print(details, flush=True)
    for seed, effort, held in [(487, 7, 1.0), (491, 10, 0.975)]:
        board = replace(board, faces=f)
        f, moves = repair(board, g, pins, seed, 0.30, 0.50, effort, held=held, show=print)
        print(len(moves), "tested edits accepted", flush=True)
    output(replace(board, faces=f), g, pins, folder, "passage")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--innsegling",
        action="store_true",
        help="Use the fixed recipe for the 314-piece nested puzzle",
    )
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--pieces", type=int, default=314)
    parser.add_argument("--ship", type=int, default=42)
    parser.add_argument("--length", type=float, default=568)
    parser.add_argument("--margin", type=float, default=29)
    parser.add_argument("--resolution", type=float, default=3.45)
    parser.add_argument("--neck", type=float, default=2.06)
    parser.add_argument("--diameter", type=float, default=4.8)
    parser.add_argument("--placed", action="store_true")
    parser.add_argument("--upright", action="store_true")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "both-easy-1441.npz")
    from threadpoolctl import threadpool_limits

    a = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        if a.innsegling:
            return innsegling(a.folder, a.weights)
        board, g, pins = build(a)
        output(board, g, pins, a.folder, "plain")
        faces, info = branch(board, anchors=pins, seed=a.seed, groups=g, spread=0.84)
        print(info)
        output(replace(board, faces=faces), g, pins, a.folder, "branched")


if __name__ == "__main__":
    main()
