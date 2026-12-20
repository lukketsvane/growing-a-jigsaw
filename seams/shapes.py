"""Read foreground silhouettes and find open recesses of arbitrary outlines."""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import cv2
import numpy as np
import shapely as sh
from scipy.ndimage import gaussian_filter1d
from .board import coordinates, Opening


@dataclass
class Shape:
    name: str
    polygon: object
    centers: np.ndarray
    radii: np.ndarray
    slots: list
    height: float


def _image(path):
    if path.suffix.lower() == ".svg":
        from resvg_py import svg_to_bytes
        svg = path.read_text(encoding="utf-8-sig")
        if re.search(r"<!ENTITY|<!DOCTYPE[^>]*\[|<(?:image|script|foreignObject)\b|@import", svg, re.I):
            raise ValueError(f"{path.name} must be a self-contained drawing")
        if re.search(r'(?:href\s*=\s*["\'](?!#)|url\(\s*["\']?(?!#))', svg, re.I):
            raise ValueError("Convert external objects to paths first")
        if re.search(r"<text\b", svg, re.I):
            raise ValueError("Convert text to paths first")
        data = svg_to_bytes(svg_string=svg, width=768, dpi=96, skip_system_fonts=True)
    else:
        data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read {path.name}")
    if image.dtype == np.uint16:
        image = (image/257).astype(np.uint8)
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 4 and image[:, :, 3].min() < 32:
        return (image[:, :, 3] >= 128).astype(np.uint8)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def silhouettes(path, inverse=False, holes="fill"):
    """Read each unconnected component as its own target. Ignore tiny specks."""
    path = Path(path)
    mask = _image(path)
    if inverse:
        mask = 1-mask
    if mask.size > 16_000_000:
        raise ValueError("Downsample this image below 16 megapixels")
    mask = np.pad(mask, 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if count <= 1:
        raise ValueError(f"No foreground in {path.name}")
    threshold = max(8., stats[1:, 4].max()*.0005)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < threshold:
            continue
        part = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        part = np.pad(part, 3)
        curves, _ = cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if len(curves) > 1 and holes == "reject":
            raise ValueError(f"Open the holes in {path.name} or use --holes fill")
        c = max(curves, key=cv2.contourArea)
        if len(c) < 4:
            continue
        v = gaussian_filter1d(c[:, 0].astype(float), max(.65, max(w, h)*.002),
                              axis=0, mode="wrap")
        poly = sh.Polygon(v).buffer(0).simplify(.0019*max(w, h))
        if poly.geom_type != "Polygon" or poly.area <= 0:
            raise ValueError(f"Use wider bridges in {path.name}")
        yield sh.Polygon(poly.exterior)


def read_shapes(paths, **kwargs):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(f for f in path.iterdir()
                                if f.suffix.lower() in {".svg", ".png", ".jpg", ".jpeg", ".webp"}))
        else:
            files.append(path)
    shapes = []
    for f in files:
        for j, p in enumerate(silhouettes(f, **kwargs)):
            shapes.append(template(p, f.stem if j == 0 else f"{f.stem}-{j+1}"))
    if not shapes:
        raise ValueError("No solid silhouettes found")
    return shapes


def disks(polygon, limit=26):
    """Cover material with a small set of inscribed disks for packing."""
    v = coordinates(polygon)
    base = v.min(0)
    scale = 184./np.ptp(v, axis=0).max()
    a = np.rint((v-base)*scale+3.).astype(np.int32)
    image = np.zeros(tuple(a.max(0)[::-1]+4), np.uint8)
    cv2.fillPoly(image, [a], 1)
    dist = cv2.distanceTransform(image, cv2.DIST_L2, 5)
    y, x = np.where(image)
    points = np.column_stack([x, y]).astype(float)
    radius = dist[y, x].astype(float)
    gap = radius.copy()
    keep = []
    for _ in range(limit):
        score = np.minimum(gap, radius)
        k = int(score.argmax())
        if score[k] < 2.4 and keep:
            break
        keep.append(k)
        dv = points - points[k]
        gap = np.minimum(gap, np.sqrt(np.einsum("ij,ij->i", dv, dv)) - radius[k])
    return (points[keep]-3.)/scale+base, np.maximum(radius[keep]-.75, .5)/scale


def recesses(poly, height):
    """Find a straight witness in each deep pocket between hull contacts."""
    v = coordinates(poly)
    hull = sh.convex_hull(poly)
    pos = {p: k for k, p in enumerate(map(tuple, v))}
    idx = sorted(pos[t] for t in map(tuple, coordinates(hull)))
    out = []
    for a, b in zip(idx, idx[1:]+[idx[0]+len(v)]):
        if b-a < 2:
            continue
        run = v[np.arange(a, b+1) % len(v)]
        u, w = run[0], run[-1]
        width = np.linalg.norm(w-u)
        if width < .085*height:
            continue
        t = (w-u)/width
        n = np.array([-t[1], t[0]])
        offsets = (run-u)@n
        depth = offsets.max()
        if depth < .105*height:
            continue
        # Probe parallel rays as well as a fan toward the deepest vertex.
        root = run[offsets.argmax()]
        base = u[None]+np.linspace(.045, .955, 43)[:, None]*(w-u)
        ends = np.vstack([base+n*depth, np.broadcast_to(root, base.shape)])
        base = np.tile(base, (2, 1))
        z = np.linspace(.035, .96, 27)
        pts = base[:, None]+z[None, :, None]*(ends-base)[:, None]
        dist = sh.distance(sh.points(pts), poly)
        good = np.minimum.accumulate(dist, axis=1)
        length = z[None]*np.linalg.norm(ends-base, axis=1)[:, None]
        merit = np.minimum(length, .48*height)*np.minimum(.103*height, good)
        merit[(good < .023*height) | (length < .082*height)] = 0.
        # A hull chord can bridge several fingers. Take a second witness
        # only when material separates the two tips inside the recess.
        keep = []
        for i in np.argsort(-merit.max(1), kind="stable"):
            j = int(merit[i].argmax())
            if merit[i, j] == 0.:
                break
            p, q = pts[i, j], base[i]
            r = min(.078*height, .78*good[i, j], .44*length[i, j])
            if any(np.linalg.norm(p-v) < max(.10*height, r+s)
                   or (not sh.intersects(poly, sh.LineString([p, v])))
                   or np.linalg.norm(q-w) < .024*height for v, w, s in keep):
                continue
            keep.append((p, q, r))
            out.append((np.stack([p, q]), r))
    return out


def template(polygon, name):
    """Unit-area local coordinates preserve aspect and relative widths."""
    if polygon.geom_type != "Polygon" or not polygon.is_valid or polygon.area <= 0:
        raise ValueError(f"{name} must be a simple outline")
    v = coordinates(polygon)
    v = (v - np.array(polygon.centroid.coords)[0])/math.sqrt(polygon.area)
    p = sh.Polygon(v)
    height = np.ptp(v, axis=0).max()
    centers, radii = disks(p)
    return Shape(name, p, centers, radii, recesses(p, height), height)


def posed(shape, i, center, size, angle):
    c, s = math.cos(angle), math.sin(angle)
    mat = np.array([[c, s], [-s, c]])*size
    poly = sh.Polygon(coordinates(shape.polygon) @ mat + center)
    slots = [Opening(i, xy@mat + center, r*size, shape.height*size)
             for xy, r in shape.slots]
    return poly, slots
