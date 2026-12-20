"""One-to-one colour prints with knockout masks at the cut coordinates."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import shapely as sh

from scripts.gallery import IDS
from scripts.passage import credits, stamp
from scripts.tide import paint
from seams.board import coordinates, load
from seams.drawing import number, path


def ink(array, lo, pitch, outline, leave, title):
    x, y, a, b = outline.bounds
    # Pixel centres align with the pigment sampler and the 3-D surface.
    offset = lo - 0.5 / pitch
    u, v = np.rint((np.array([x, y]) - lo) * pitch).astype(int).clip(1) - 1
    w, z = np.ceil((np.array([a, b]) - lo) * pitch).astype(int) + 2
    crop = array[v:z, u:w]
    x0, y0 = offset + np.array([u, v]) / pitch
    ok, pic = cv2.imencode(
        ".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6]
    )
    if not ok:
        raise ValueError("Check print encoding")
    shapes = " ".join(path(coordinates(r), True, 6) for r in [outline, *leave])
    width, height = number(a - x), number(b - y)
    f = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}mm" height="{height}mm" viewBox="{number(x)} {number(y)} {width} {height}">',
        "<title>Growing a Jigsaw</title>",
        f'<defs><clipPath id="colour"><path clip-rule="evenodd" fill-rule="evenodd" d="{shapes}"/></clipPath></defs>',
        f'<image clip-path="url(#colour)" preserveAspectRatio="none" x="{number(x0)}" y="{number(y0)}" width="{number(crop.shape[1] / pitch)}" height="{number(crop.shape[0] / pitch)}" xlink:href="data:image/png;base64,',
        base64.b64encode(pic).decode("ascii"),
        '"/></svg>\n',
    ]
    return stamp("".join(f), title, credits(IDS, title))


def prints(src, dest, res=12):
    root = load(src.with_suffix(".npz"))
    d = json.loads(src.with_suffix(".json").read_text())
    g = np.array(d["groups"])
    pins = np.array(d["protected"])
    color, lo = paint(root, g, pins, res, wires=False, texture=True)
    dest.mkdir(exist_ok=True, parents=True)
    part = sh.coverage_union_all(root.faces[g == 1])
    for name, p, held in [("animal", root.domain, pins), ("ship", part, pins[g[pins] == 1])]:
        title = "Innsegling / print / " + name
        doc = ink(color, lo, res, p, root.faces[held], title)
        f = dest / ("print-" + name + ".svg")
        f.write_text(doc, encoding="utf-8")
        print(f.name, len(doc), "bytes", p.bounds, len(held), "unprinted figures")
        del doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ppm", type=float, default=12)
    a = p.parse_args()
    cv2.setNumThreads(1)
    prints(a.source, a.output, a.ppm)
