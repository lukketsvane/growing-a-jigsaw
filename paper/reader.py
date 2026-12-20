"""Two paper puzzles. PDF vectors come from the public cuts and the printed lines.

Run python -m paper.reader with the paper dependencies from the repository root.
"""

import csv
import json
import math
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import shapely as sh
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from paper.ink import PROJECT, WHITE, B, K, Plate
from scripts.rings import first_sheet, solution
from scripts.ways import PORTS
from seams.drawing import readback
from seams.itinerary import point
from seams.modules import location, rotation

BASE = "https://lukketsvane.github.io/growing-a-jigsaw/"
ART = "https://github.com/lukketsvane/growing-a-jigsaw/blob/main/examples/"
NAVY = "#182744"
PALE = "#9ba9c4"
RUST = "#bd4122"
SCALE = mm / math.sqrt(2)
WIDTH, HEIGHT = 297 * mm, 210 * mm
M = 30
THE_ORDER = (3, 0, 4, 2, 1)
ANGLES = (90, 180, -90, 90, 180)


def crew():
    src = PROJECT / "examples/innsegling"
    rows = list(csv.DictReader((src / "piece-index.csv").read_text().splitlines()))
    pts = sh.points([(float(a["x_mm"]), float(a["y_mm"])) for a in rows])
    source = (src / "01-complete-314.svg").read_text(encoding="utf-8")
    _, pieces, _ = readback(source, 314, like=pts)
    hull = np.array([a["group"] == "hull" for a in rows])
    drawn = np.array([a["protected"] == "1" for a in rows])
    bodies = pieces[hull & drawn]
    assert len(bodies) == 5 and hull.sum() == 42
    assert np.all(np.diff(sh.get_x(sh.centroid(bodies))) > 0)
    return pieces[hull], bodies


@lru_cache(maxsize=1)
def ink_paths():
    src = PROJECT / "examples/farlei" / "print-314.svg"
    root = ET.parse(src).getroot()
    data = json.loads((PROJECT / "docs/assets/farlei.json").read_text())
    assert data["radius"] == 54 and data["ports"] == [list(p) for p in PORTS]
    out = []
    for i, g in enumerate(root[2]):
        assert g.get("id") == f"f{i}"
        # The second solid path in each section prints the corresponding figure.
        _, face = [p for p in g[1] if p.get("fill") not in (None, "none")]
        d = face.get("d")
        assert d.startswith("M") and d.endswith("Z")
        figure = np.fromstring(d[1:-1].replace(",", " "), sep=" ").reshape(-1, 2)
        line = np.asarray(data["arcs"][i])
        # Replace web coordinates rounded to .001 mm with exact side midpoints.
        line = line[np.r_[True, np.any(np.diff(line, axis=0) != 0, axis=1)]]
        if np.linalg.norm(line[0] - point(PORTS[i][0], 54)) > 0.001:
            line = line[::-1]
        for j, p in zip((0, -1), PORTS[i], strict=True):
            target = point(p, 54)
            assert np.linalg.norm(line[j] - target) < 0.001
            line[j] = target
        assert sh.LineString(line).distance(sh.Polygon(figure)) > 2
        out.append((figure, line))
    assert len(out) == 19
    return out


def matrix(angle=0):
    """Row-vector rotation in a frame where positive y points down."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, s], [-s, c]])


def corners(radius, angle=0):
    return radius * np.asarray([[1, 0] @ rotation(k) for k in range(6)]) @ matrix(angle)


def draw_tile(page, centre, radius, index, shift, angle=0, ground=None, sw=0.56):
    boundary = centre + corners(radius, angle)
    page.path(boundary, None, 0, ground or WHITE, True)
    if index is not None:
        glyph, wire = ink_paths()[index]
        project = (radius / 54) * rotation(shift) @ matrix(angle)
        page.path(centre + glyph @ project, None, 0, B if index < 7 else K, True)
        page.c.saveState()
        page.c.setLineCap(0)
        page.path(centre + wire @ project, RUST, radius * 3.86 / 54)
        page.c.restoreState()
    page.path(boundary, K, sw, None, True)


class Leaf(Plate):
    def __init__(self, path, factor):
        self.w, self.h = WIDTH, HEIGHT
        self.factor = factor
        size = (self.w, self.h) if factor == 1 else (420 * mm, 297 * mm)
        self.c = canvas.Canvas(
            str(path), pagesize=size, initialFontName="R", invariant=1, pageCompression=1
        )
        self.c.setAuthor("Iver Finne")
        self.c.setCreator("Growing a jigsaw")
        self.c.setTitle("Five people and one line")
        self.c.setSubject("Two paper puzzles from Growing a jigsaw")
        self.fonts = []

    def href(self, x, y, label, link, size=11.5):
        self.text(x, y, label, "R", size, B)
        w = pdfmetrics.stringWidth(label, "R", size)
        self.c.linkURL(link, (x, self.h - y - 3, x + w, self.h - y + size), relative=1, thickness=0)
        return x + w

    def header(self, name, page):
        self.c.scale(self.factor, self.factor)
        self.c.setLineCap(1)
        self.c.setLineJoin(1)
        self.c.bookmarkPage(name)
        self.c.addOutlineEntry(name, name)
        self.text(M, 37, "Growing a jigsaw", "R", 12)
        self.text(self.w / 2, 37, name, "I", 12, K, "mid")
        self.text(self.w - M, 37, str(page), "R", 12, K, "end")
        self.line((M, 43), (self.w - M, 43), K, 0.55)

    def footer(self, name):
        self.line((M, self.h - 46), (self.w - M, self.h - 46), K, 0.5)
        y = self.h - 31
        who = "Iver Finne · Adapted from SHFA / University of Gothenburg"
        self.text(M, y, who, "R", 11.5)
        x = M + pdfmetrics.stringWidth(who, "R", 11.5) + 10
        if name == "answers":
            x = self.href(x, y, "Innsegling", ART + "innsegling/CREDITS.txt")
            x = self.href(x + 10, y, "Farlei", ART + "farlei/CREDITS.txt")
        else:
            x = self.href(x, y, "Drawing credits", ART + name + "/CREDITS.txt")
        x = self.href(x + 11, y, "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
        if name != "answers":
            self.href(x + 14, y, "Answers", BASE + "answers.pdf")
        address = BASE.rstrip("/").removeprefix("https://")
        self.href(self.w - M - pdfmetrics.stringWidth(address, "R", 11.5), y, address, BASE)
        self.c.showPage()


def five(page):
    page.header("Innsegling", 1)
    page.text(M, 78, "Five people", "B", 29)
    page.text(
        WIDTH - M,
        76,
        "Cut out the five red figures. Turn them until they fit. Keep them face up.",
        "R",
        15.4,
        K,
        "end",
    )
    pieces, people = crew()
    ship = sh.coverage_union_all(pieces)
    origin = np.asarray(ship.bounds).reshape(2, 2).mean(axis=0)

    def pos(xy):
        return (np.asarray(xy) - origin) * SCALE + [WIDTH / 2, 240]

    page.polygon(ship, pos, None, 0, NAVY)
    for f in pieces:
        page.polygon(f, pos, PALE, 0.47)
    for f in people:
        page.polygon(f, pos, None, 0, WHITE)
    page.text(M, 407, "Two pairs started from the same drawings. Look at the feet.", "I", 15.4)
    line = 40 * mm / page.factor
    x = WIDTH - M - line
    page.text(x - 9, 406, "40 mm", "R", 12, K, "end")
    page.line((x, 402), (x + line, 402), K, 0.7)
    for mark in [x, x + line]:
        page.line((mark, 398), (mark, 406), K, 0.7)
    page.line((M, 420), (WIDTH - M, 420), K, 0.48, (2.8, 2))
    for j, k in enumerate(THE_ORDER):
        xy = sh.get_coordinates(people[k]) @ matrix(ANGLES[j])
        cen = (xy.max(axis=0) + xy.min(axis=0)) * 0.5
        x = M + (j + 0.5) * (WIDTH - 2 * M) / 5
        page.path((xy - cen) * SCALE + [x, 476], None, 0, RUST, True)
        page.text(x, 537, chr(65 + j), "B", 16, K, "mid")
    page.footer("innsegling")


def nineteen(page):
    page.header("Farlei", 2)
    page.text(M, 82, "One line", "B", 29)
    plan = first_sheet()
    radius = 55.8
    for i, site in enumerate(plan.cells):
        centre = np.array([WIDTH - M - 4 * radius - 4, HEIGHT / 2]) + location(*site, radius)
        draw_tile(page, centre, radius, i, plan.turns[i])
    page.text(M, 116, "Cut along the straight edges.", "R", 17.4)
    page.text(M, 135, "Keep every figure face up.", "R", 17.4)
    page.text(M, 183, "Seven", "B", 19)
    for j, t in enumerate(
        [
            "Start with the seven blue figures.",
            "Turn the animal in the middle so the",
            "red line visits all seven and comes",
            "back to the animal.",
        ]
    ):
        page.text(M, 207 + 19 * j, t, "R", 17.4)
    page.text(M, 309, "Nineteen", "B", 19)
    for j, t in enumerate(
        [
            "Add the twelve black figures around",
            "the outside. Turn or swap sections",
            "until one line runs through all",
            "nineteen and comes back.",
        ]
    ):
        page.text(M, 333 + 19 * j, t, "R", 17.4)
    page.text(M, 446, "Can all seven blue figures stay", "I", 18)
    page.text(M, 467, "inside the ring?", "I", 18)
    page.href(M, 531, "Try another arrangement on screen", BASE + "#farlei", 14)
    page.footer("farlei")


def answers(path):
    page = Leaf(path, 1)
    page.c.setTitle("Five people and one line. The answers")
    page.header("The answers", 1)
    page.text(M, 83, "B   E   D   A   C", "B", 25)
    page.text(M, 112, "Turn B and E upside down. Turn D and A", "R", 16)
    page.text(M, 130, "a quarter turn to the left and C to the right.", "R", 16)
    pieces, people = crew()
    ship = sh.coverage_union_all(pieces)
    origin = np.asarray(ship.bounds).reshape(2, 2).mean(axis=0)

    def pos(xy):
        return (np.asarray(xy) - origin) * 1.04 + [M + 175, 234]

    page.polygon(ship, pos, None, 0, NAVY)
    for f in pieces:
        page.polygon(f, pos, PALE, 0.38)
    for j, f in enumerate(people):
        page.polygon(f, pos, WHITE, 0.6, RUST)
        page.text(
            pos(f.centroid.coords[0])[0], 334, chr(65 + THE_ORDER.index(j)), "B", 15, K, "mid"
        )
    page.line((M, 355), (M + 347, 355), K, 0.5)
    page.text(M, 387, "Seven", "B", 22)
    page.text(M, 415, "Turn the blue animal", "R", 16)
    page.text(M, 433, "one step to the left.", "R", 16)
    page.text(M, 468, "Follow the line past", "R", 16)
    page.text(M, 486, "both ships.", "R", 16)
    start = first_sheet()
    for i, c in enumerate(start.cells[:7]):
        draw_tile(page, np.array([M + 260, 451]) + location(*c, 32), 32, i, 0, sw=0.45)
    x = M + 397
    page.text(x, 83, "One exchange", "B", 25)
    page.text(x, 112, "Swap the centre with the top. Turn the blue animal", "R", 16)
    page.text(x, 130, "two steps to the left. Turn both blue ships, the person", "R", 16)
    page.text(x, 148, "above the centre and the animal at the upper right.", "R", 16)
    plan = solution()
    for i, c in enumerate(plan.cells):
        draw_tile(page, np.array([x + 193, 351]) + location(*c, 42), 42, i, plan.turns[i], sw=0.45)
    page.footer("answers")
    page.c.save()


def render(path, factor=1):
    page = Leaf(path, factor)
    five(page)
    nineteen(page)
    page.c.save()


if __name__ == "__main__":
    render(PROJECT / "docs/puzzles.pdf")
    render(PROJECT / "docs/puzzles-a3.pdf", math.sqrt(2))

    answers(PROJECT / "docs/answers.pdf")
