"""One real transfer, four views. The graphics come from the deployed checkpoint."""
from pathlib import Path
import numpy as np
import shapely as sh
import cv2
from threadpoolctl import threadpool_limits

from seams.board import coordinates
from seams.competition import draw
from seams.design import domain
from seams.drawing import path
from seams.metrics import allocation
from seams.pack import pack
from seams.shapes import read_shapes

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#2246b4"
INK = "#101010"


def example():
    s = read_shapes([ROOT/"examples"/"rock"/"figure.svg"])
    layout = pack(s, domain(254), 25, seed=9, upright=True)
    b = draw(layout)
    allocation_by_piece, _ = allocation(b)
    score = 1.e9
    top = None
    for k, op in enumerate(b.openings):
        i = op.owner
        j = int(allocation_by_piece[k].argmax())
        # Restrict to the stroke ending between the feet.
        h = np.array(b.targets[i].bounds).reshape(2, 2)
        if (op.path[-1, 1]-h[0, 1])/(h[1, 1]-h[0, 1]) < .90:
            continue
        if allocation_by_piece[k, j] < .85 or not b.faces[i].touches(b.faces[j]):
            continue
        for g in range(len(b.faces)):
            if g in (i, j):
                continue
            ids = [i, j, g]
            if not all(b.faces[q].touches(b.faces[g]) for q in (i, j)):
                continue
            faces = b.faces[ids]
            targets = b.targets[ids]
            pts = sh.get_coordinates(np.r_[targets, faces])
            scale = np.ptp(pts, axis=0).max()
            overlap = sh.area(sh.intersection(faces, targets))/sh.area(sh.union(faces, targets))
            # Prefer compact, recognizable triples with no edge of the frame.
            cost = (scale**2/sh.area(faces).sum()+2*int(sh.touches(faces, b.domain.boundary).any())
                    -1.7*overlap[0]-overlap.mean()-.4*allocation_by_piece[k, j])
            if cost < score:
                score = cost
                top = (b, ids, k, allocation_by_piece[k, j])
    if top is None:
        raise ValueError("No matching transfer")
    return top


def build():
    board, ids, k, share = example()
    line = board.openings[k]
    faces = board.faces[ids]
    targets = board.targets[ids]
    pts = sh.get_coordinates(np.r_[targets, faces])
    mid = .5*(pts.max(0)+pts.min(0))
    scale = 236/np.ptp(pts, axis=0).max()
    image = ['<svg viewBox="0 0 1200 252" xmlns="http://www.w3.org/2000/svg" '
             'stroke-linecap="round" stroke-linejoin="round" fill="none">',
             '<title>One neighbour holds the gap between the legs</title>',
             '<desc>Drawing after Broström and Ihrestam via SHFA. CC BY 4.0. '
             'Adapted contours and growth by Iver Finne. See data/rock/sources.csv.</desc>']
    def mark(p, col, fill="none", stroke=1.75, extra=""):
        image.append(f'<path d="{path(p, True, 2)}" stroke="{col}" stroke-width="{stroke}" '
                     f'fill="{fill}" {extra}/>')
    source = coordinates(targets[0])
    center = .5*(source.max(0)+source.min(0))
    mark((source-center)*(172/np.ptp(source, axis=0).max())+[150, 126], INK, INK)
    for x in (300, 600, 900):
        image.append(f'<path d="M{x-13} 126h26m-7 -7 7 7-7 7" stroke="{INK}" stroke-width="1.9"/>')
    for idx, xx in enumerate((450, 750, 1050)):
        def point(x):
            return (x-mid)*scale+[xx, 126]
        for j, p in enumerate(faces if idx == 2 else targets):
            mark(point(coordinates(p)), INK, BLUE if j == 1 and idx == 2 else "white")
        if idx != 1:
            continue
        # The arrow shows the source of the material, not a physical trajectory.
        mark(point(coordinates(sh.LineString(line.path).buffer(line.radius))), BLUE, "none",
             2., 'stroke-dasharray="1 4"')
        start = point(np.array(targets[1].centroid.coords)[0])
        tip = point(line.path.mean(0))
        v = tip-start
        side = np.array([-v[1], v[0]])
        c = (start+tip)*.5+side*.22
        d = (c-tip)/np.linalg.norm(c-tip)
        a = np.array([-d[1], d[0]])
        def xy(p):
            return f"{p[0]:.2f} {p[1]:.2f}"
        tip = tip+3.*d
        image.append(f'<path d="M{xy(start)}Q{xy(c)} {xy(tip)}" stroke="{BLUE}" stroke-width="3.5"/>')
        mark(np.array([tip-3*d, tip+d*10+a*5, tip+d*7, tip+d*10-a*5]), BLUE, BLUE, 1.)
    image.append("</svg>")
    (ROOT/"docs"/"assets"/"transfer.svg").write_bytes(("\n".join(image)+"\n").encode())
    print("Transfer", ids, "stroke", k, "share", round(share, 5))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        build()
