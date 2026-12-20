"""An SVG for editing, and a separate rendering for the paper and the preview."""
from collections import Counter
import re
import xml.etree.ElementTree as ET
import numpy as np
import shapely as sh
from .board import coordinates, audit
from .moves import boundary_index, shared_runs


def number(x):
    return f"{x:.7f}".rstrip("0").rstrip(".") or "0"


def path(points, close=False, places=7):
    points = np.round(points, places)
    # Consecutive samples can coincide after decimal formatting.
    keep = np.r_[True, (points[1:] != points[:-1]).any(1)]
    points = points[keep]
    if len(points) < 2:
        raise ValueError("A contour vanished at export precision")
    text = " ".join(f"{number(a)},{number(b)}" for a, b in points)
    return "M"+text+("Z" if close else "")


def interfaces(faces):
    x = [coordinates(p) for p in faces]
    index = boundary_index(x)
    for i in range(len(x)):
        for j, _, _, run in shared_runs(i, x, index):
            if i < j:
                yield run


def _header(domain):
    x, y, b, d = domain.bounds
    w, h = number(b-x), number(d-y)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" '
            f'viewBox="{number(x)} {number(y)} {w} {h}">')


def export_svg(board, faces=None):
    """Emit the shared linework first and the single perimeter last."""
    faces = board.faces if faces is None else faces
    audit(faces, board.domain)
    parts = [_header(board.domain), '<title>Growing a Jigsaw</title>',
             '<g id="seams" stroke="#0000ff" fill="none" stroke-width="0.08">']
    parts += [f'<path d="{path(x)}"/>' for x in interfaces(faces)]
    parts.append('</g>')
    perimeter = path(coordinates(board.domain), True)
    parts.append(f'<path id="perimeter" d="{perimeter}" fill="none" stroke="#ff0000" '
                 'stroke-width="0.08"/>')
    parts.append('</svg>')
    return "\n".join(parts)+"\n"


def readback(svg, count, like=None):
    """Only for SVGs written above. Check the actual rounded paths, including the frame."""
    root = ET.fromstring(svg)
    curves = []
    for element in root.iter("{http://www.w3.org/2000/svg}path"):
        d = element.get("d")
        if not re.fullmatch(r"M[0-9., \-]+Z?", d):
            raise ValueError("Unexpected path command")
        pts = np.fromstring(d[1:].rstrip("Z").replace(",", " "), sep=" ").reshape(-1, 2)
        if d.endswith("Z"):
            pts = np.vstack([pts, pts[0]])
        curves.append(pts)
    if not curves:
        raise ValueError("No linework")
    lines = sh.multilinestrings([sh.LineString(x) for x in curves])
    length = lines.length
    graph = sh.node(lines)
    if abs(graph.length-length) > max(1e-6, length*1e-10):
        raise ValueError("Overlapping cut lines")
    poly, cuts, dangles, invalid = sh.polygonize_full(sh.get_parts(graph))
    if (len(poly.geoms) != count or not cuts.is_empty or not dangles.is_empty or
            not invalid.is_empty or sh.get_num_interior_rings(sh.get_parts(poly)).any()):
        raise ValueError("Contour readback failed")
    frame = sh.Polygon(curves[-1])
    audit(sh.get_parts(poly), frame)
    info = dict(pieces=count, seams=len(curves)-1, line_mm=length,
                width_mm=frame.bounds[2]-frame.bounds[0], height_mm=frame.bounds[3]-frame.bounds[1])
    if like is None:
        return info
    parts = sh.get_parts(poly)
    a, b = sh.STRtree(parts).query(sh.point_on_surface(like), predicate="within")
    if len(a) != count or len(set(a)) != count or len(set(b)) != count:
        raise ValueError("Cannot match the readback to the original faces")
    return info, parts[b[a.argsort()]], frame


def preview(board, faces, anchors=(), places=3):
    """Path data only. Callers control colour, scale, captions and typography."""
    def polygon(p):
        return path(coordinates(p), True, places)
    return dict(box=[*board.domain.bounds[:2],
                     *np.subtract(board.domain.bounds[2:], board.domain.bounds[:2]).tolist()],
                face=[polygon(faces[i]) for i in anchors],
                seams=[path(x, False, places) for x in interfaces(faces)],
                border=polygon(board.domain),
                tiles=[polygon(p) for p in faces],
                selected=[int(i) for i in anchors],
                targets=[polygon(p) for p in board.targets])


def plate_svg(board, faces=None, anchors=(), color="#2346b0"):
    if faces is None:
        faces = board.faces
    data = preview(board, faces, anchors, 5)
    parts = [_header(board.domain)]
    parts.extend(f'<path fill="{color}" d="{d}"/>' for d in data["face"])
    line = number(max(data["box"][2:])*.0016)
    parts.append(f'<g fill="none" stroke="#111113" stroke-width="{line}" '
                 'stroke-linecap="round" stroke-linejoin="round">')
    parts.extend(f'<path d="{d}"/>' for d in data["seams"]+[data["border"]])
    return "\n".join([*parts, "</g>", "</svg>"])+"\n"
