"""Small vector drawing helpers for the paper. All positions are in PDF points."""

import math
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
W = 399.97
K = "#111214"
B = "#173f90"
G = "#75777b"
FOG = "#c1c3c6"
PALE = "#ececef"
WASH = "#e2eafa"
RED = "#b34426"
CLAY = "#f6ded4"
WHITE = "#ffffff"
for tag, font in {"R": "Regular", "B": "SemiBold", "I": "Italic"}.items():
    pdfmetrics.registerFont(TTFont(tag, str(HERE / "fonts" / f"CrimsonPro-{font}.ttf")))


def mapping(bounds, x, y, w, h, pad=0.0):
    origin, end = np.array(bounds).reshape(2, 2)
    s = min((np.array([w, h]) - 2 * pad) / np.maximum(end - origin, 1.0e-6))

    def transfer(points):
        return (np.asarray(points) - 0.5 * (origin + end)) * s + [
            x + 0.5 * w,
            y + 0.5 * h,
        ]

    transfer.scale = s
    return transfer


class Plate:
    def __init__(self, name, height, width=W):
        path = HERE / "fig" / (name + ".pdf")
        path.parent.mkdir(exist_ok=True, parents=True)
        self.w, self.h = width, height
        self.c = canvas.Canvas(
            str(path),
            pagesize=(width, height),
            initialFontName="R",
            pageCompression=1,
            invariant=1,
        )
        self.c.setCreator("Growing a jigsaw")
        self.c.setTitle(path.stem)
        self.c.setAuthor("Iver Finne")
        self.c.setLineCap(1)
        self.c.setLineJoin(1)
        self.fonts = []

    def finish(self):
        self.c.showPage()
        self.c.save()

    def text(self, x, y, t, font="R", size=10.0, color=K, at="left"):
        c = self.c
        w = pdfmetrics.stringWidth(str(t), font, size)
        a = x - {"left": 0, "mid": w / 2, "end": w}[at]
        if a < -0.2 or a + w > self.w + 0.2 or y > self.h + 0.2:
            raise ValueError(f"{t} at {a}, {y} lies outside the figure")
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        c.drawString(a, self.h - y, str(t))
        self.fonts.append((a, y, w, size, str(t)))

    def head(self, letter, x, y, title):
        self.text(x, y, letter, "B", 10.6)
        self.text(x + 12, y, title, "B", 10.6)

    def style(self, line, sw, fill=None, dash=()):
        if line:
            self.c.setStrokeColor(HexColor(line))
            self.c.setLineWidth(sw)
            self.c.setDash(list(dash))
        if fill:
            self.c.setFillColor(HexColor(fill))

    def path(self, points, line=K, sw=0.65, fill=None, closed=False, dash=()):
        pts = np.asarray(points)
        if not pts.size:
            return
        self.style(line, sw, fill, dash)
        p = self.c.beginPath()
        p.moveTo(pts[0, 0], self.h - pts[0, 1])
        for x, y in pts[1:]:
            p.lineTo(x, self.h - y)
        if closed:
            p.close()
        self.c.drawPath(p, stroke=bool(line), fill=bool(fill))

    def polygon(self, poly, tr, line=K, sw=0.65, fill=None, dash=()):
        if poly.is_empty:
            return
        if hasattr(poly, "geoms"):
            for part in poly.geoms:
                self.polygon(part, tr, line, sw, fill, dash)
            return
        if poly.geom_type not in {"Polygon", "LineString", "LinearRing"}:
            return
        contours = (
            [poly.exterior] + list(poly.interiors)
            if poly.geom_type == "Polygon"
            else [poly]
        )
        self.style(line, sw, fill, dash)
        p = self.c.beginPath()
        for ring in contours:
            coords = tr(ring.coords)
            p.moveTo(coords[0, 0], self.h - coords[0, 1])
            for x, y in coords[1:]:
                p.lineTo(x, self.h - y)
            if poly.geom_type == "Polygon":
                p.close()
        self.c.drawPath(p, stroke=bool(line), fill=bool(fill), fillMode=0)

    def line(self, a, b, color=K, sw=0.65, dash=()):
        self.path([a, b], color, sw, dash=dash)

    def dot(self, x, y, r=1.5, fill=K, line=None, sw=0.6):
        self.style(line, sw, fill)
        self.c.circle(x, self.h - y, r, stroke=bool(line), fill=bool(fill))

    def rect(self, x, y, w, h, line=K, sw=0.65, fill=None, dash=()):
        self.style(line, sw, fill, dash)
        self.c.rect(x, self.h - y - h, w, h, fill=bool(fill), stroke=bool(line))

    def arrowhead(self, a, b, color=K, sz=4.5):
        d = np.subtract(b, a)
        d = d / max(np.linalg.norm(d), 1.0e-4)
        l = b - d * sz
        n = np.array([-d[1], d[0]]) * sz * 0.38
        self.path([l + n, b, l - n, l + d * sz * 0.18], None, 0.0, color, True)

    def arrow(self, a, b, color=K, sw=0.76, sz=4.6, dash=()):
        self.line(a, b, color, sw, dash)
        self.arrowhead(a, b, color, sz)

    def curve(self, a, k1, k2, b, color=K, sw=0.76, sz=4.6, dash=()):
        self.style(color, sw, dash=dash)
        pts = [(x, self.h - y) for x, y in (a, k1, k2, b)]
        self.c.bezier(*(t for pair in pts for t in pair))
        if sz:
            self.arrowhead(k2, b, color, sz)

    def board(self, faces, tr, colors=None, ink=K, sw=0.55):
        if colors is not None:
            for i, face in enumerate(faces):
                if i in colors:
                    self.polygon(face, tr, None, 0, colors[i])
        for f in faces:
            self.polygon(f, tr, ink, sw)

    def key(self, x, y, n, color=K):
        self.dot(x, y, 5.6, color)
        self.text(x, y + 2.7, n, "B", 9.0, WHITE, "mid")

    def bracket(self, x, y, u, v, s=3.0, color=K):
        d = math.hypot(u - x, v - y)
        n = s * np.array([y - v, u - x]) / d
        self.line((x, y), (u, v), color, 0.52)
        for t in ([x, y], [u, v]):
            self.line(t - n, t + n, color, 0.52)
