"""One development window, before and after the geometric decoder."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from paper.ink import PALE, RED, WASH, WHITE, B, K, Plate, W, mapping
from scripts.certificate import disk_support, score_margins
from scripts.inspection import roundtrip
from scripts.per_gap import marks, raster
from scripts.synthetic import read_layout
from seams.board import masks
from seams.competition import Atlas, Field, bids, contest, project
from seams.metrics import allocation, width_mask


def fields(panel, layout, model, obs, k):
    scores = list(bids(panel, model, layout))
    z, source = raster(panel, scores)
    radius = np.clip(panel.channels(0)[9, 0, 0] / 127.0 * 3.2 * 1.10 + 0.28, 1.59, 3.40)
    raw = score_margins(z)
    routed = disk_support(raw, source, radius, tip=2)
    _, owner, ix, mass = obs
    who = owner[k]
    area = (raw.reshape(len(z), -1)[:, ix[k]] > 0) @ mass[k]
    area[who] = 0.0
    donor = int(np.argmax(area))
    h, w = source.shape[1:]
    part = source[donor].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    r = np.unravel_index(part.argmax(), part.shape)
    root = (np.array(r[::-1]) * 2 + 1) * panel.step
    board = roundtrip(project(layout, *contest(layout, panel, scores)))[0]
    traced = allocation(board)[0][k]
    through = (routed.reshape(len(z), -1)[:, ix[k]] > 0) @ mass[k]
    return (
        board,
        root,
        donor,
        raw > 0,
        routed > 0,
        (area[donor], through[donor], traced[donor]),
    )


def shape(mask, step, box):
    y, x = np.nonzero(mask)
    return sh.coverage_union_all(
        sh.box(x * step, y * step, (x + 1) * step, (y + 1) * step)
    ).intersection(box)


def make(file, keys, which, name, span):
    layout = read_layout(file)
    atlas = Atlas(layout)
    k = which
    samples = marks(layout, atlas.shape[0])
    data = [fields(atlas, layout, Field(model), samples, k) for model in keys]
    tag = layout.openings[k].owner
    window = masks(layout)[0][k]
    step = atlas.step[0]
    allpts = np.array([data[0][1], data[1][1], *window.exterior.coords]) / step
    lo = allpts.min(0)
    hi = allpts.max(0)
    cells = max(span, int(np.ceil(max(hi - lo) + 9)))
    start = np.maximum(
        0, np.minimum(np.rint((lo + hi - cells) / 2), atlas.shape[0] - cells)
    )
    box = sh.box(*(start * step), *((start + cells) * step))
    page = Plate(name, 286)
    width = 112.5
    xs = np.linspace(27.0, W - width - 0.5, 3)
    for x, title, letter in zip(
        xs, ["Highest score", "Reaches its root", "Exported piece"], "abc"
    ):
        page.head(letter, x, 9.5, title)
    for row, (board, root, d, raw, route, fractions) in enumerate(data):
        print(
            file.stem,
            k,
            "donor",
            d,
            "marks",
            fractions,
            "width",
            sum(width_mask(board.faces)),
            "source",
            tag,
            "winner",
            allocation(board)[0][k].max(),
        )
        y = 17.0 + row * 134
        page.c.saveState()
        page.c.translate(15.0, page.h - y - width / 2)
        page.c.rotate(90.0)
        from reportlab.lib.colors import HexColor

        page.c.setFillColor(HexColor(K))
        page.c.setFont("I", 11.4)
        page.c.drawCentredString(0.0, 0.0, ("Point control", "Path training")[row])
        page.c.restoreState()
        for col, x in enumerate(xs):
            tr = mapping(box.bounds, x, y, width, width)
            if col < 2:
                page.polygon(shape(raw[tag], step, box), tr, None, 0, PALE)
                page.polygon(shape(raw[d], step, box), tr, None, 0, WASH)
                page.polygon(
                    shape((route if col else raw)[d], step, box), tr, None, 0, B
                )
            else:
                for i, t in enumerate(board.faces):
                    if i == tag or i == d:
                        page.polygon(
                            t.intersection(box), tr, None, 0, B if i == d else PALE
                        )
                for f in board.faces:
                    page.polygon(f.boundary.intersection(box), tr, K, 0.64)
            if col < 2:
                page.dot(*tr(root), 2.65, WHITE, K, 0.64)
                page.dot(*tr(root), 1.0, K)
            page.polygon(window, tr, WHITE, 2.1)
            page.polygon(window, tr, RED, 1.16)
            page.rect(x, y, width, width, K, 0.56)
            page.text(
                x + width / 2,
                y + 124.0,
                f"{fractions[col]:.0%} of window",
                "R",
                10.35,
                K,
                "mid",
            )
    page.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--net", type=Path, nargs=2, required=True)
    p.add_argument("--case", default="820015/10")
    p.add_argument("--span", type=int, default=41)
    p.add_argument("--name", default="handover")
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        a, b = args.case.split("/")
        make(args.root / (a + ".npz"), args.net, int(b), args.name, args.span)
