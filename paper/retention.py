"""Show the same collection of windows under three tests."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from paper.ink import FOG, WHITE, B, K, Plate


def chart(source, point, path, target):
    marks = defaultdict(dict)
    labels = [point, path]
    with source.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] not in labels:
                continue
            key = int(r["seed"]), int(r["window"])
            if key in marks[r["model"]] or r.get("error"):
                raise ValueError(f"Unpaired measurements {key}")
            marks[r["model"]][key] = [int(r[k]) for k in ("raw", "routed", "success")]
    if not marks[point] or set(marks[point]) != set(marks[path]):
        raise ValueError("Both models must face exactly the same windows")
    n = len(marks[point])
    data = [[sum(m) for m in zip(*marks[j].values())] for j in labels]
    print(n, data)
    p = Plate(target, 99.5)
    x = [101, 238, 363]
    y = [[27 + (1.0 - num / n) * 104 for num in row] for row in data]
    for j, title in enumerate(["Local wins", "Connected wins", "After export"]):
        p.text(x[j], 9.5, title, "B", 10.35, K, "mid")
        p.line((x[j], 15), (x[j], 96), FOG, 0.36, (1.2, 2))
    names = ["Point control", "Disk paths"]
    for i, c in enumerate([K, B]):
        p.path(list(zip(x, y[i])), c, 0.99, None, False, (3.0, 2.4) if not i else ())
        p.text(0, 29 + i * 18, names[i], "B", 10.35, c)
        p.line(
            (64, 26 + i * 18), (73, 26 + i * 18), c, 0.86, (3.0, 2.4) if not i else ()
        )
        p.line((73, 26 + i * 18), (x[0], y[i][0]), c, 0.86, (3.0, 2.4) if not i else ())
        for j, number in enumerate(data[i]):
            is_top = y[i][j] < y[1 - i][j]
            a, b = x[j], y[i][j]
            p.dot(a, b, 2.55, WHITE if not i else c, c, 0.95)
            off = -5.4 if is_top else 12.2
            p.rect(a - 13, b + off - 7.9, 26, 10, None, 0, WHITE)
            p.text(a, b + off, f"{number:,}", "B", 10.4, c, "mid")
    p.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--point", default="pixel")
    p.add_argument("--path", default="path")
    p.add_argument("--name", default="retention")
    a = p.parse_args()
    chart(a.source, a.point, a.path, a.name)
