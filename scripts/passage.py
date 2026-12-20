"""Publish the layered Innsegling example and test the actual serialized paths."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.gallery import IDS, SOURCES
from seams.board import Board, audit, load
from seams.drawing import export_svg, readback
from seams.guard import Limits
from seams.metrics import width_mask
from seams.slide import assess


def credits(source_ids, title):
    credit = [
        f"{title}. Iver Finne. Silhouettes adapted, smoothed, scaled and joined for a jigsaw.",
        "Rock art images via SHFA / University of Gothenburg. Adaptations under CC BY 4.0.",
        "https://creativecommons.org/licenses/by/4.0/",
    ]
    for i in sorted(set(source_ids)):
        r = SOURCES[i]
        credit.append(f"{i:02} · {r['site']} · {r['creator']} · {r['source_url']}")
    return "\n".join(credit)


def plain(faces):
    domain = sh.coverage_union_all(faces)
    audit(faces, domain)
    return Board(faces, faces.copy(), [], "_" * len(faces), domain)


def stamp(s, title, credit):
    return s.replace(
        "<title>Growing a Jigsaw</title>",
        "<title>" + escape(title) + "</title>\n<desc>" + escape(credit) + "</desc>",
    )


def group_drawing(pieces, title, credit, prefix):
    drawing = plain(pieces)
    svg = stamp(export_svg(drawing), title, credit)
    prefix.write_text(svg, encoding="utf-8", newline="\n")
    data = prefix.read_bytes()
    info, parts, domain = readback(data.decode(), len(pieces), pieces)
    info["sha256"] = hashlib.sha256(data).hexdigest()
    info["max_delta_mm2"] = float(sh.area(sh.symmetric_difference(parts, pieces)).max())
    if info["max_delta_mm2"] > 1.0e-3:
        raise ValueError("Geometry changed in export")
    return info, parts


def check(faces):
    out = {}
    for kerf in (0.20, 0.25, 0.30):
        w = int(width_mask(faces, Limits(kerf_mm=kerf)).sum())
        a = assess(faces, kerf)
        out[f"{kerf:.2f}"] = dict(connected_width=w, slide=a)
        print(
            len(faces),
            "kerf",
            kerf,
            "sound",
            w,
            "blocked",
            [(d, x["blocked"], x["open_degrees"]) for d, x in a.items()],
            flush=True,
        )
    return out


def accepted(report, n):
    return all(
        r["connected_width"] == n and all(u["all_groups"] for u in r["slide"].values())
        for r in report.values()
    )


def seams(folder, dest, board, groups, pins, ids):
    credit = credits(IDS, "Innsegling")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "CREDITS.txt").write_text(credit + "\n", encoding="utf-8")
    buffer = io.StringIO()
    table = csv.DictWriter(
        buffer,
        fieldnames=["piece", "group", "source", "protected", "x_mm", "y_mm", "area_mm2", "overlap"],
    )
    table.writeheader()
    for i, (p, t) in enumerate(zip(board.faces, board.targets)):
        x, y = p.representative_point().coords[0]
        table.writerow(
            dict(
                piece=i + 1,
                group="hull" if groups[i] else "animal",
                source=ids[i],
                protected=int(i in pins),
                x_mm=round(x, 3),
                y_mm=round(y, 3),
                area_mm2=round(p.area, 3),
                overlap=round(p.intersection(t).area / p.union(t).area, 6),
            )
        )
    (dest / "piece-index.csv").write_text(buffer.getvalue(), encoding="utf-8", newline="")
    faces = board.faces
    fleet = faces[groups == 1]
    herd = faces[groups == 0]
    hull = sh.coverage_union_all(fleet)
    if hull.geom_type != "Polygon" or hull.interiors:
        raise ValueError("Hull is not a single silhouette")
    reduced = np.r_[herd, np.array([hull])]
    parts = {}
    checks = {}
    all_ok = True
    for name, p in [
        ("01-complete-314", faces),
        ("02-ship-42", fleet),
        ("03-solid-insert-273", reduced),
    ]:
        print(name, flush=True)
        info, q = group_drawing(p, "Innsegling / " + name, credit, dest / (name + ".svg"))
        parts[name] = info
        checks[name] = check(q)
        all_ok = all_ok and accepted(checks[name], len(p))
        if name.startswith("01"):
            just = q[groups == 0]
            print("empty", flush=True)
            checks["empty-272"] = check(just)
            all_ok = all_ok and accepted(checks["empty-272"], len(just))
            common = sh.coverage_union_all(q[groups == 1])
        if name.startswith("02"):
            if not sh.coverage_union_all(q).equals(common):
                raise ValueError("Ship mismatch")
        if name.startswith("03"):
            if not q[-1].equals(common):
                raise ValueError("Insert mismatch")
    report = dict(drawings=parts, tests=checks, passed=all_ok)
    (dest / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not all_ok:
        raise ValueError("Candidate failed audit")
    return report


def publish(src, dest):
    board = load(src.with_suffix(".npz"))
    d = json.loads(src.with_suffix(".json").read_text())
    g = np.array(d["groups"])
    if len(g) != 314 or sum(g) != 42:
        raise ValueError("Unexpected edition")
    return seams(src.parent, dest, board, g, d["protected"], d["sources"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    x = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        publish(x.source, x.output)
