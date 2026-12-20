"""An intervention on a single neighbouring hull, no retained outlines."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from paper.ink import CLAY, PALE, PROJECT, RED, WASH, B, K, Plate, mapping
from scripts.inspection import roundtrip
from scripts.per_gap import vector
from seams.board import masks
from seams.competition import Field, draw
from seams.pack import Layout
from seams.shapes import posed, read_shapes


def pair(boat, rotated=False, shift=0.0):
    domain = sh.box(0.0, 0.0, 50.0, 36.0)
    entries = [
        ((25.0 + shift, 9.8), 20.0, np.pi if rotated else 0.0),
        ((25.0, 27.0), 20.0, 0.0),
    ]
    faces, slots = zip(*(posed(boat, i, *args) for i, args in enumerate(entries)))
    targets = np.array(faces)
    layout = Layout(
        targets,
        list(sum(slots, [])),
        "bb",
        domain,
        np.array([a[0] for a in entries]),
        domain.area,
        sh.union_all(faces).area / domain.area,
    )
    index = max(
        (i for i, g in enumerate(layout.openings) if g.owner == 1),
        key=lambda i: np.linalg.norm(np.diff(layout.openings[i].path, axis=0)),
    )
    return layout, index


def sample(layout, index, model):
    b = roundtrip(draw(layout, model))[0]
    ink, shares, _, after, sound = vector(b)
    return b, ink[1], shares[index, 0], after[index, 0], sound.sum()


def picture(net):
    boat = read_shapes([PROJECT / "examples" / "rock" / "boat.svg"])[0]
    sheet = Plate("boats", 250)
    xs = [0.6, 137.4, 274.2]
    for title, letter, x in zip(
        ("Two outlines", "Nearest drawing", "Learned scores"), "abc", xs
    ):
        sheet.head(letter, x, 10, title)
    for row, y in enumerate((18.0, 135.0)):
        layout, idx = pair(boat, bool(row))
        window = masks(layout)[0][idx]
        for col, x in enumerate(xs):
            tx = mapping(layout.domain.bounds, x, y, 125.0, 90.0)
            if col:
                b, ink, share, after, w = sample(
                    layout, idx, "distance" if col == 1 else net
                )
                sheet.polygon(b.faces[0], tx, None, 0, WASH)
                for target in layout.targets:
                    sheet.polygon(
                        target,
                        tx,
                        None,
                        0,
                        PALE if target == layout.targets[1] else "#C0D2F5",
                    )
                sheet.polygon(window, tx, None, 0, CLAY)
                edge = sh.intersection(b.faces[0].boundary, b.faces[1].boundary)
                sheet.polygon(edge, tx, K, 0.94)
                sheet.polygon(window, tx, RED, 0.69)
                title = f"{100 * share:.0f}% of gap"
                keep = f"{100 * ink:.0f}% of hull"
                sheet.text(
                    x + 62.5, y + 102.5, title + "  ·  " + keep, "R", 9.6, K, "mid"
                )
                print("boats", row, col, share, ink, after, w, flush=True)
            else:
                sheet.polygon(layout.targets[0], tx, None, 0, B)
                sheet.polygon(layout.targets[1], tx, None, 0, K)
                sheet.polygon(window, tx, RED, 0.70, CLAY)
                sheet.text(
                    x + 62.5,
                    y + 102.5,
                    ("Hulls parallel", "Upper boat turned 180°")[row],
                    "I",
                    10,
                    K,
                    "mid",
                )
            sheet.rect(x, y, 125.0, 90.0, K, 0.54)
    sheet.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--weights",
        type=Path,
        default=PROJECT / "weights" / "study" / "arm-clean-1441.npz",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        picture(Field(args.weights))
