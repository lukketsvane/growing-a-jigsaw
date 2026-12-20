"""Plot every paired observation in the two primary comparisons."""

from collections import Counter

import numpy as np

from paper.ink import PALE, PROJECT, RED, WHITE, B, K, Plate
from scripts.estimates import index, lines, panel

SOURCE = PROJECT / "results" / "study"
FITS = ("1441", "2557", "7993")


def points():
    rows = index(lines(SOURCE / "sheets.jsonl"))
    cases = list(lines(SOURCE / "inputs.jsonl"))

    def collect(model):
        methods = (
            [model + "-" + s for s in FITS] if model in ("path", "point") else [model]
        )
        data, eligible = panel(rows, cases, "fixed9", methods)
        return data[eligible, :, 0].mean(axis=1)

    return [
        ("a", "Fixed positions", "Point", "Path", collect("point"), collect("path")),
        (
            "b",
            "Fixed allocator",
            "Geometry",
            "Learned",
            collect("shared"),
            collect("both"),
        ),
    ]


def draw():
    p = Plate("paired", 220)
    for k, (code, title, first, second, x, y) in enumerate(points()):
        left = 26.0 + 205.5 * k
        size = 151.8
        bottom = 181.1
        top = bottom - size
        p.head(code, left - 25.5, 9.5, title)
        p.text(left, top - 5.5, second + " (%)", "I", 10.0)
        for t in (0, 25, 50, 75, 100):
            i, j = left + size * t / 100, bottom - size * t / 100
            if t:
                p.line((i, bottom), (i, top), PALE, 0.53)
                p.line((left, j), (left + size, j), PALE, 0.53)
            p.line((left - 2.2, j), (left, j), K, 0.5)
            p.line((i, bottom), (i, bottom + 2.2), K, 0.5)
            p.text(left - 4.8, j + 2.8, t, "R", 9.3, K, "end")
            p.text(i, bottom + 11, t, "R", 9.3, K, "mid")
        p.path([(left, top), (left, bottom), (left + size, bottom)], K, 0.58)
        p.line((left, bottom), (left + size, top), K, 0.63, (2.0, 2.0))
        counts = Counter(zip(x.round(9), y.round(9)))
        for (u, v), freq in sorted(counts.items(), key=lambda pair: -pair[1]):
            colour = K if u == v else B if v > u else RED
            p.dot(
                left + size * u,
                bottom - size * v,
                1.58 * np.sqrt(freq),
                colour,
                WHITE,
                0.26,
            )
        p.text(left + size / 2, bottom + 23, first + " (%)", "I", 10.0, K, "mid")
        delta = np.round(y - x, 9)
        stat = [
            (np.sum(delta > 0), "higher", B),
            (np.sum(delta == 0), "equal", K),
            (np.sum(delta < 0), "lower", RED),
        ]
        for j, (count, label, colour) in enumerate(stat):
            p.text(
                left + size / 2 + (j - 1) * 60,
                218,
                f"{count} {label}",
                "B",
                9.8,
                colour,
                "mid",
            )
        print(title, x.mean(), y.mean(), len(x), len(counts), stat)
    p.finish()


if __name__ == "__main__":
    draw()
