"""Translate the same audited faces into bevelled meshes in millimetres."""

import json
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from scripts.tide import paint
from seams.board import coordinates, load


def rim(c):
    edges = np.roll(c, -1, axis=0) - c
    normals = np.column_stack([-edges[:, 1], edges[:, 0]]) / np.linalg.norm(edges, axis=1)[:, None]
    avg = (normals + np.roll(normals, 1, axis=0)) * 0.5
    inner = avg / np.einsum("ij,ij->i", avg, avg).clip(0.52)[:, None]
    for distance in [0.104, 0.070, 0.035, 0.01, 0]:
        p = c + distance * inner
        cap = sh.Polygon(p)
        if cap.is_valid:
            return p
    raise ValueError("Unable to build a simple bevel")


def mesh(face):
    post = face.buffer(-0.125, quad_segs=12)
    if post.geom_type != "Polygon" or post.is_empty or post.interiors:
        raise ValueError("Kerf broke a face")
    c = coordinates(post.simplify(0.009))
    r = rim(c)
    tri = sh.constrained_delaunay_triangles(sh.Polygon(r))
    t = sh.get_coordinates(tri).reshape(-1, 4, 2)[:, :3].copy()
    a, b, c0 = t.transpose(1, 0, 2)
    flip = (b[:, 0] - a[:, 0]) * (c0[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (c0[:, 0] - a[:, 0])
    t[flip] = t[flip, ::-1]
    d, cap = cKDTree(r).query(t)
    if d.max() > 1.0e-6:
        raise ValueError("Unexpected vertex on a face")
    n = len(c)
    v = np.concatenate(
        [np.column_stack([p, np.full(n, z)]) for p, z in [(r, 0.0), (c, 0.12), (c, 3.83), (r, 4.0)]]
    )
    # Convert the screen coordinates to a right-handed world. Flip winding once.
    i = np.arange(3 * n)
    j = (i + 1) % n + n * (i // n)
    sides = np.vstack([np.column_stack((i, j, j + n)), np.column_stack((i, j + n, i + n))])
    tri = np.vstack([cap[:, ::-1], sides, cap + n * 3])[:, ::-1]
    mt = np.r_[np.full(len(cap), 1), np.tile(np.repeat([1, 1, 2], n), 2), np.zeros(len(cap), int)]
    return v, tri, mt


def scene(folder, key, ppm=5.0, ink="tide"):
    b = load(folder / (key + ".npz"))
    d = json.loads((folder / (key + ".json")).read_text())
    g = np.array(d["groups"])
    if ink == "tide":
        sheet, origin = paint(b, g, d["protected"], ppm, False, True)
        path = folder / (key + "-ink.png")
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    else:
        raise ValueError("Unknown print layer")
    pts = []
    loops = []
    material = []
    ids = []
    count = 0
    for i, face in enumerate(b.faces):
        points, tri, mt = mesh(face)
        pts.append(points)
        loops.append(tri + count)
        material.append(np.where(mt == 0, 3 + g[i] if i in d["protected"] else 0, mt))
        ids.append(np.full(len(points), i))
        count += len(points)
    p = np.concatenate(pts)
    uv = (p[:, :2] - origin) * ppm / np.array(sheet.shape[:2])[::-1]
    uv[:, 1] = 1.0 - uv[:, 1]
    p[:, 1] *= -1.0
    info = dict(
        v=p.astype("f"),
        tri=np.concatenate(loops).astype("i"),
        m=np.concatenate(material).astype("i"),
        ids=np.concatenate(ids).astype("i"),
        uv=uv.astype("f"),
        g=g,
        pins=d["protected"],
        centers=sh.get_coordinates(sh.centroid(b.faces)) * [1.0, -1.0],
        length=sh.area(b.faces),
    )
    np.savez_compressed(folder / (key + "-scene.npz"), **info)
    print(len(b.faces), "pieces", len(info["v"]), "vertices", len(info["tri"]), "triangles")
    print([(i, *np.round(info["centers"][i]).astype(int)) for i in d["protected"]])


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    scene(Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]))
