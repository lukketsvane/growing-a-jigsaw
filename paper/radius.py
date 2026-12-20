"""An example of a tie at the bottleneck and the two empirical survival curves."""

import csv

import numpy as np

from paper.ink import CLAY, FOG, PALE, PROJECT, RED, WHITE, B, K, Plate


def draw():
    p = Plate("radius", 151)
    p.head("a", 0.6, 9.5, "Losing a connection")
    p.head("b", 195, 9.5, "Windows passing on the grid")
    x, w = 3.5, 8.5
    for j, t in enumerate([28, 94]):
        p.text(0.6, t - 5, "Margin .06" if j == 0 else "A tie in one column", "I", 9.6)
        for c in range(20):
            for r in range(5):
                if (r == 0 or r == 4) and 5 < c < 12:
                    continue
                fill = (
                    (B if c < 9 or not j else FOG)
                    if c != 9
                    else (RED if not j else CLAY)
                )
                p.rect(x + c * w, t + r * w, w, w, WHITE, 0.42, fill)
        p.rect(x + 14 * w, t + 1 * w, 4 * w, 3 * w, K if j else WHITE, 1.08)
        p.dot(x + 2.5 * w, t + 2.5 * w, 2.4, WHITE)
        if j == 0:
            p.line((x + 2.5 * w, t + 2.5 * w), (x + 15.5 * w, t + 2.5 * w), WHITE, 0.92)
        else:
            p.line((x + 2.5 * w, t + 2.5 * w), (x + 8.5 * w, t + 2.5 * w), WHITE, 0.92)
    p.text(x + 2.5 * w, 147, "root", "I", 9.6, K, "mid")
    p.text(x + 9.5 * w, 147, "tie", "I", 9.6, RED, "mid")
    p.text(x + 16 * w, 147, "window", "I", 9.6, K, "mid")
    with (PROJECT / "results/study/windows.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))
    x0 = 222.0
    x1 = 389.5
    y0 = 121.7
    y1 = 23.0

    def xy(t, n):
        return (x0 + t * (x1 - x0) / 0.3, y0 - n * (y0 - y1) / 3000.0)

    for n in range(0, 3001, 1000):
        a, b = xy(0, n)
        p.line((a - 2.5, b), (x1, b), PALE if n else K, 0.59)
        p.text(a - 4.1, b + 3, f"{n:,}", "R", 9.2, K, "end")
    p.line(xy(0, 0), xy(0, 3000), K, 0.65)
    for i in range(4):
        a, b = xy(i / 10, 0)
        p.line((a, b), (a, b + 2.4), K, 0.61)
        p.text(a, b + 11, str(i / 10), "R", 9.25, K, "mid")
    p.text((x0 + x1) / 2, 147, "Maximum change per score", "I", 9.6, K, "mid")
    for model, tag, color, off in (
        ("pixel", "Point", K, 13.0),
        ("path", "Path", B, -6.0),
    ):
        v = np.sort([float(r["slack"]) for r in rows if r["model"] == model])
        assert len(v) == 3693

        def count(t):
            return len(v) - np.searchsorted(v, t, side="right")

        print(tag, [(t, count(t)) for t in (0.0, 0.012, 0.05, 0.1, 0.2)])
        dist = np.unique(np.r_[0.0, v[(v > 0) & (v < 0.30)], 0.30])
        y = count(dist)
        trail = [xy(0, y[0])]
        for j in range(1, len(y)):
            trail += [xy(dist[j], y[j - 1]), xy(dist[j], y[j])]
        p.path(trail, color, 1.17, dash=(3, 1.5) if model == "pixel" else ())
        a, b = xy(0.05, count(0.05))
        p.dot(a, b, 1.85, color)
        p.text(a, b + off, tag, "B", 9.7, color, "mid")
    p.finish()


if __name__ == "__main__":
    draw()
