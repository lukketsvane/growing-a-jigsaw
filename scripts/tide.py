"""Compute printable level sets of the jigsaw's own boundary and inner waterline."""

import json
from pathlib import Path

import cv2
import numpy as np
import shapely as sh

from seams.board import coordinates, load


def raster(poly, size, scale, origin):
    out = np.zeros(size, np.uint8)
    q = np.rint((coordinates(poly) - origin) * scale * 16).astype(np.int32)
    cv2.fillPoly(out, [q], 1, shift=4)
    return out


def _distance(mask, scale, sigma):
    d = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d -= outside
    return cv2.GaussianBlur(d / scale, (0, 0), sigma * scale)


def field(board, g, res=3.0):
    lo, hi = np.reshape(board.domain.bounds, (2, 2))
    loc = lo - 2
    shape = tuple(np.ceil((hi - lo + 4) * res).astype(int)[::-1])
    shore = sh.coverage_union_all(board.faces[g == 1])
    crest = raster(board.domain, shape, res, loc)
    sea = raster(shore, shape, res, loc)
    d = _distance(crest, res, 1.8)
    s = _distance(sea, res, 1.05)
    # A smoothed distance makes the turning points of the contours visible.
    depth = -np.logaddexp(-0.30 * d, 0.30 * s) / 0.30
    depth = cv2.GaussianBlur(depth, (0, 0), 2.5 * res)
    return loc, shape, res, d, s, depth


def palette(code):
    return np.array([list(bytes.fromhex(c)) for c in code.strip().split()], np.float32)


BLUE = palette("0c1128 111839 1b2856 202d73 1f36a0 2445c0 3c61c9 708dd8 aebee7 ced8ec")
FIRE = palette("56142a 83152b a82421 d53818 e95519 f46b21 fb9028 f9b446 f5cf70 ffe1a2")
IVORY = palette("8d5931 ab7745 c1955b cfa26c d7ae74 e0b87b eac88f f0d79f f7e2ac ffeac3")


def pigments(y, x, d, s, h, water):
    # Printed tide curves bend around the ship and the edge, never at arbitrary tile cuts.
    t = h * 0.089 + 0.0024 * x + 0.00024 * y
    phase = (
        h
        + 0.30 * np.sin(t * 0.92 + 0.053 * x - 0.017 * y)
        + 0.12 * np.sin(0.29 * x + 0.20 * y + 0.23 * h)
    )
    q = phase * 0.156 - 0.0045 * y + 0.0019 * x
    val = 0.6 * np.cos(1.33 * q + 0.008 * x) + 0.40 * np.sin(0.133 * y - 0.05 * x + 0.42 * q)
    u = 0.043 * h + 0.0011 * y + 0.00153 * x + 0.11 * val
    edge = np.mod(q + 0.06 * np.cos(q * 4.5 + x * 0.03), 1.0)
    tone = (
        2.3 + 1.6 * np.sin(u * 6.28) + 0.75 * np.cos(2.7 * q + 0.002 * x) + 0.9 * np.sin(q * 0.44)
    )
    tone += np.where(edge < 0.35, 1.1, -0.38)
    tone += np.where((edge > 0.63) & (edge < 0.67), 1.6, 0.0)
    tone += np.where((np.mod(q * 0.5, 1) < 0.037), 3.7, 0.0)
    fine = np.mod(q * 3.0, 1.0)
    tone += np.clip(1.0 - np.minimum(fine, 1.0 - fine) * 8.0, 0, 1) * (2.2 + 0.63 * val)
    tone += np.where((np.mod(q + 0.22, 3.0) < 0.09) & (val > 0.08), 3.0, 0)
    tone += np.where(d < 1.6, 1.6, 0)
    dark = BLUE[np.clip(np.rint(tone), 0, 9).astype("i")]
    f = s * 0.272 + 0.0038 * x + 0.004 * y
    light = (
        4.2 + 1.75 * np.sin(f * 1.78) + 1.4 * np.sin(0.038 * x - 0.05 * y) + 0.8 * np.sin(f * 5.1)
    )
    light += np.where(np.mod(f, 1.0) < 0.08, 1.65, -0.3)
    light += np.where(np.mod(f * 0.5, 1) < 0.017, 2.4, 0)
    light += np.where(s < 1.0, 2.0, 0)
    hot = FIRE[np.clip(np.rint(light), 0, 9).astype("i")]
    return np.where(water[..., None], hot, dark)


def paint(board, g, pins, res=4.0, wires=True, texture=False, quiet=False):
    origin, shape, scale, coast, ship, h = field(board, g, min(3.0, res))
    size = tuple(np.ceil(np.array(shape) * res / scale).astype(int))
    if res != scale:
        coast, ship, h = (
            cv2.resize(t, size[::-1], interpolation=cv2.INTER_CUBIC) for t in (coast, ship, h)
        )
    water = raster(sh.coverage_union_all(board.faces[g == 1]), size, res, origin) > 0
    pos = np.arange(size[1], dtype=np.float32)[None, :] / res + origin[0]
    paint = np.empty((*size, 3), np.uint8)
    for a in range(0, size[0], 128):
        b = a + 128
        y = np.arange(a, min(size[0], b), dtype=np.float32)[:, None] / res + origin[1]
        q = np.s_[a:b, :]
        p = pigments(y, pos, coast[q], ship[q], h[q], water[q])
        paint[q] = p.astype(np.uint8)
    if not texture:
        mask = raster(board.domain, size, res, origin)
        paint[mask == 0] = [248, 246, 242]
    for i, face in enumerate(board.faces):
        if (i not in pins or texture) and not wires:
            continue
        contour = np.rint((coordinates(face) - origin) * res * 16).astype(np.int32)
        if i in pins and not texture:
            cv2.fillPoly(
                paint, [contour], (249, 223, 174) if g[i] == 0 else (255, 240, 184), shift=4
            )
        if wires:
            cv2.polylines(
                paint,
                [contour],
                True,
                (12, 10, 15),
                max(1, round(0.23 * res)),
                lineType=cv2.LINE_AA,
                shift=4,
            )
    return paint, origin


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("board", type=Path)
    parser.add_argument("--ppm", type=float, default=3.0)
    parser.add_argument("--texture", action="store_true")
    a = parser.parse_args()
    cv2.setNumThreads(1)
    board = load(a.board.with_suffix(".npz"))
    data = json.loads(a.board.with_suffix(".json").read_text())
    out, origin = paint(
        board, np.asarray(data["groups"]), data["protected"], a.ppm, not a.texture, a.texture
    )
    label = "tide" if not a.texture else "deposit"
    print("origin", origin, "size", out.shape)
    cv2.imwrite(
        str(a.board.parent / (a.board.name + "-" + label + ".png")),
        cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
    )
