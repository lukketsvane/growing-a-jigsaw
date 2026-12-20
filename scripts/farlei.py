"""Farlei. Vector ink and cut plates generated from fitted faces of the same puzzle."""

import argparse
from pathlib import Path

import numpy as np
import shapely as sh
from shapely import affinity

from scripts.gallery import IDS
from scripts.passage import credits, stamp
from scripts.ribbon import thread
from scripts.ways import PORTS, layout
from seams.board import coordinates, load
from seams.drawing import interfaces, number, path
from seams.itinerary import seam_error
from seams.modules import Rosette, assemble

PALETTES = {
    # ground, fine, glyph, ribbon, rim, highlight, seam, board
    "sun": ("f6e5bb", "c59251", "201f23", "c53520", "6b1f1b", "ffe9b2", "37251a", "fffdf7"),
    "night": ("121e36", "58719c", "fdd797", "e94628", "eca65a", "ffd987", "040a14", "e7dece"),
    "white": ("fffdfa", "cbbdb2", "121218", "cf3723", "fffefa", "fec787", "222128", "ffffff"),
    "red": ("a42d26", "eb8667", "f9e3b2", "142540", "f9d793", "a6c1ca", "2b1c19", "fff2d6"),
}


def bundle(src, count, t, quick=False):
    tiles = [load(src / f"sector-{i:02}.npz") for i in range(count)]
    arcs = []
    for i, b in enumerate(tiles):
        cache = src / f"wire-{i:02}.npy"
        if quick and cache.exists():
            arcs.append(np.load(cache, allow_pickle=False))
            continue
        p = PORTS[i]
        options = [thread(t, b.faces[-1], p)]
        if (p[1] - p[0]) % 6 == 3:
            options.append(thread(t, b.faces[-1], p, True))
        w, clear = max(options, key=lambda o: o[1])
        if clear < 2.10:
            raise ValueError(f"Check print clearance on sector {i}, {clear}")
        arcs.append(w)
        if quick:
            np.save(cache, w)
    return tiles, arcs


def vector(g, chord=0.045):
    return coordinates(g.simplify(chord, preserve_topology=True))


def sprig(p, w, c, alpha=1, attr=""):
    return f'<path d="{p}" fill="none" stroke="#{c}" stroke-width="{w}" opacity="{alpha}" {attr}/>'


def streaks(i, glyph, palette):
    base, fine, ink, ribbon, rim, highlight, edge, bg = palette
    # Elevation lines bend around the selected figure. Each one is a parallel
    # contour of the actual cut, with minor exterior islands omitted.
    out = []
    for j in range(1, 11):
        q = glyph.buffer(0.56 + j**1.18 * 0.66, quad_segs=5)
        out.append(
            sprig(
                path(vector(q, 0.084), True, 2),
                0.225 if j % 4 else 0.41,
                fine,
                0.72 if j % 4 else 0.84,
            )
        )
    for j in range(198):
        t = 2 * np.pi * j / 198
        m = np.array([np.cos(t), np.sin(t)])
        r = 32.4 + 1.6 * np.cos(6 * t) + 0.64 * np.sin(12 * t)
        b = min(1.0, 0.5 + 0.54 * np.cos(6 * t))
        line = np.array([r + (j % 3 != 0) * 2.1, 70])[:, None] * m
        out.append(
            sprig(path(line, False, 2), 0.2 if j % 3 else 0.38, fine, round(0.36 + 0.35 * b, 2))
        )
    out.append(sprig(path(vector(glyph.buffer(1.0)), True, 2), 0.36, ink, 0.68))
    return out


def ink(i, t, b, a, theme="sun", style="print", key="f"):
    palette = PALETTES[theme]
    base, fine, shadow, color, rim, flare, cut, bg = palette
    hull = path(t.line - t.offset, True, 4)
    glyph = affinity.translate(b.faces[-1], *-t.offset)
    sigil = path(coordinates(glyph), True, 4)
    mark = [f'<path fill="#{base}" d="{hull}"/>']
    if style != "trace":
        mark.extend(streaks(i, glyph, palette))
    mark.append(f'<path fill="#{shadow}" d="{sigil}"/>')
    if style != "trace":
        finepath = " ".join(
            path(vector(q, 0.065), True, 2)
            for q in sh.get_parts(glyph.buffer(-0.85))
            if q.area > 2.0
        )
        if finepath:
            mark.append(sprig(finepath, 0.195, base, 0.46))
    # Extend the ink into the clip by the same amount at either end.
    p = np.vstack([a[0] * 1.09, a, a[-1] * 1.09])
    wire = path(p, False, 4)
    mark.append(sprig(wire, 4.14, rim, 1))
    mark.append(sprig(wire, 3.54, color, 1))
    if style != "trace":
        mark.append(sprig(wire, 2.52, flare, 0.82))
        mark.append(sprig(wire, 2.06, color))
        mark.append(
            sprig(wire, 0.46, flare, 0.94, 'stroke-dasharray=".32 1.48" stroke-linecap="round"')
        )
    lines = [
        f'<g id="{key}{i}"><clipPath id="{key}clip{i}"><path d="{hull}"/></clipPath>',
        f'<g clip-path="url(#{key}clip{i})">',
        *mark,
        "</g>",
    ]
    if style in ("proof", "trace"):
        paths = " ".join(path(x - t.offset, False, 3) for x in interfaces(b.faces))
        lines.append(f'<g class="parting-lines">{sprig(paths, 0.276, cut, 0.94)}')
        if theme == "night":
            lines.append(sprig(paths, 0.098, "f7e9be", 0.35))
        lines.append(sprig(hull, 0.28, cut))
        lines.append("</g>")
    return "\n".join(lines + ["</g>"])


def plate(t, tiles, arcs, which, theme="sun", style="proof", margin=9.0, background=True):
    if which == "extension":
        from seams.itinerary import Plan

        plan = Plan([(i, j - (i // 2)) for i in range(4) for j in range(3)], [0] * 12, [], False)
    else:
        plan = layout(which)
        dx, angle = seam_error(arcs, plan, t.r)
        if dx > 1e-5 or angle > 0.001:
            raise ValueError("Ink disconnect")
    board, groups, centers = assemble(
        t, tiles[: len(plan.cells)], plan.cells, plan.turns, openwork=True
    )
    x, y, a, b = board.domain.bounds
    w, h = number(a - x + margin * 2), number(b - y + margin * 2)
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}mm" height="{h}mm" viewBox="{number(x - margin)} {number(y - margin)} {w} {h}" stroke-linejoin="round">',
        "<title>Growing a Jigsaw</title>",
        "<defs>",
    ]
    for i in range(len(centers)):
        s.append(ink(i, t, tiles[i], arcs[i], theme, style))
    s.append("</defs>")
    if background:
        s.append(
            f'<rect x="{number(x - margin)}" y="{number(y - margin)}" width="{w}" height="{h}" fill="#{PALETTES[theme][-1]}"/>'
        )
    for i, ((x, y), z) in enumerate(zip(centers, plan.turns)):
        s.append(
            f'<use xlink:href="#f{i}" transform="translate({number(x)} {number(y)}) rotate({z * 60})"/>'
        )
    s.append("</svg>")
    title = f"Farlei / {which} / {len(board.faces)} pieces / {style}"
    return stamp("\n".join(s) + "\n", title, credits(IDS, title))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plans", nargs="+", default=["rose", "tide"])
    p.add_argument("--themes", nargs="+", default=["sun"])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--png", type=int)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    t = Rosette()
    n = max(len(layout(w).cells) for w in args.plans)
    tiles, arcs = bundle(args.library, n, t, args.quick)
    for w in args.plans:
        for c in args.themes:
            v = plate(t, tiles, arcs, w, c)
            prefix = args.out / f"{w}-{c}"
            prefix.with_suffix(".svg").write_text(v, encoding="utf-8")
            if args.png:
                import resvg_py

                pic = resvg_py.svg_to_bytes(svg_string=v, dpi=96, width=args.png)
                prefix.with_suffix(".png").write_bytes(pic)
            print(w, c, flush=True)


if __name__ == "__main__":
    main()
