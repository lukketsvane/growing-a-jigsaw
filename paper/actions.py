"""An assignment, a deterministic contact fit and a learned placement on the same inputs."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from paper.ink import CLAY, PALE, RED, WHITE, G, K, Plate, W, mapping
from scripts.gallery import art
from scripts.inspection import roundtrip
from scripts.per_gap import vector
from scripts.place_bench import generate, setting
from seams.board import masks
from seams.competition import Field, draw
from seams.metrics import width_mask

RULES = [
    ("a", "Contact only", "default"),
    ("b", "Geometric placement", "shared+contact/1/.25/.20/2/34"),
    ("c", "Learned placement", "value/initial/.2/.5/0/0+energy/.05/.5/.25/0/34"),
]


def experiment(m, values, potentials, ids, seed):
    square = sh.box(0.0, 0.0, 99.0, 99.0)
    job = ([art(i) for i in ids], square, 9, seed, False)
    for letter, name, rule in RULES:
        call = setting(rule, values, potentials)
        layout = generate(*job, 88, call)
        board, _ = roundtrip(draw(layout, m))
        ink, shares, _, _, sound = vector(board)
        donor = shares.argmax(1)
        who = np.array([p.owner for p in board.openings], int)
        keep = (shares.max(1) >= 0.75) & (ink[who] >= 0.90) & sound[who] & sound[donor]
        yield letter, name, board, keep, ink.mean(), width_mask(board.faces).sum()


def view(m, values, potentials, ids, seed, name="positions"):
    page = Plate(name, 304)
    width = 125.0
    for j, (letter, title, b, hits, ink, passed) in enumerate(
        experiment(m, values, potentials, ids, seed)
    ):
        x = 0.55 + j * (W - 1.10 - width) / 2
        page.head(letter, x, 9.5, title)
        windows = masks(b)[0]
        for row, y in enumerate((16.0, 151.5)):
            project = mapping(b.domain.bounds, x, y, width, width)
            if row:
                for i, face in enumerate(b.faces):
                    page.polygon(face, project, None, 0, WHITE)
                    page.polygon(
                        b.targets[i].intersection(face), project, None, 0, PALE
                    )
                for face in b.faces:
                    page.polygon(face, project, K, 0.58)
                for chosen, w in zip(hits, windows):
                    if not chosen:
                        page.polygon(w, project, RED, 0.48, CLAY)
                        t = (
                            project(w.representative_point().coords)[0]
                            if not w.is_empty
                            else []
                        )
                        if len(t):
                            page.dot(*t, 1.08, RED)
            else:
                for t in b.targets:
                    page.polygon(t.intersection(b.domain), project, WHITE, 0.62, K)
            page.rect(x, y, width, width, K, 0.58)
        page.text(
            x + width / 2,
            289,
            f"{hits.sum()} of {len(hits)} openings",
            "B",
            10.35,
            K,
            "mid",
        )
        page.text(
            x + width / 2, 300.5, f"{ink:.1%} of input retained", "I", 9.6, G, "mid"
        )
        print(seed, ids, title, hits.sum(), len(hits), float(ink), passed)
    page.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--values", type=Path, required=True)
    p.add_argument("--potentials", type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="+", default=[26, 10, 37])
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--name", default="positions")
    a = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        view(Field(a.weights), a.values, a.potentials, a.ids, a.seed, a.name)
