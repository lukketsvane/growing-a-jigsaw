"""Bake the real 19 modular ink plates once and retain the combinatorics in JSON."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import resvg_py

from scripts.farlei import bundle, ink
from scripts.ways import PATHS, PORTS, layout
from seams.drawing import path
from seams.itinerary import arrangements, cycles
from seams.modules import Rosette


def make(src, out, pixels=508):
    out.mkdir(exist_ok=True, parents=True)
    t = Rosette()
    tiles, arcs = bundle(src, 19, t, quick=True)
    r = 67.0
    atlas = np.zeros((4 * pixels, 5 * pixels, 4), np.uint8)
    for i, b in enumerate(tiles):
        art = ink(i, t, b, arcs[i], "night", "proof")
        art = art.replace(
            'stroke-width="0.098" opacity="0.35"', 'stroke-width="0.185" opacity="0.60"'
        )
        content = f'<svg xmlns="http://www.w3.org/2000/svg" width="{pixels}" height="{pixels}" viewBox="{-r} {-r} {r * 2} {r * 2}">{art}</svg>'
        png = resvg_py.svg_to_bytes(svg_string=content, dpi=96)
        z = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        assert z.shape == (pixels, pixels, 4)
        assert z[:, :, 3].max() == 255 and z[:, 0, 3].max() == z[0, :, 3].max() == 0
        y, x = divmod(i, 5)
        atlas[y * pixels : (y + 1) * pixels, x * pixels : (x + 1) * pixels] = z
    ok, encoded = cv2.imencode(".webp", atlas, [cv2.IMWRITE_WEBP_QUALITY, 94])
    if not ok:
        raise ValueError("Check WebP support")
    (out / "farlei.webp").write_bytes(encoded.tobytes())
    plans = {}
    for name in PATHS:
        q = layout(name)
        u = PORTS[: len(q.cells)]
        routes = list(cycles(q.cells, u))
        plans[name] = dict(
            sites=q.cells,
            turns=q.turns,
            order=q.order,
            closed=q.closed,
            choices=routes,
            total=arrangements(u, len(routes)),
        )
    hull = path(t.line - t.offset, True, 2)
    data = dict(
        plans=plans,
        span=2 * r,
        radius=t.r,
        ports=PORTS,
        hull=hull,
        sizes=[len(b.faces) for b in tiles],
        arcs=[w[::4].round(3).tolist() + [w[-1].round(3).tolist()] for w in arcs],
    )
    txt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (out / "farlei.json").write_text(txt + "\n", encoding="utf-8", newline="\n")
    print("WebP", len(encoded), "bytes", "JSON", len(txt), "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path, default=Path("docs/assets"))
    a = p.parse_args()
    cv2.setNumThreads(1)
    make(a.src, a.out)
