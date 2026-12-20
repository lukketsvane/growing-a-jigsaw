"""Artist-facing entry point. The library, command and browser run the same code."""
from dataclasses import dataclass
import math
import numpy as np
import shapely as sh
from .anchors import illustrated
from .board import coordinates
from .drawing import export_svg, preview, readback
from .metrics import summary
from .pack import pack
from .predict import Field
from .shapes import silhouettes, read_shapes


def domain(width, height=None, outline=None):
    if not (math.isfinite(width) and width > 0):
        raise ValueError("Width must be a positive number")
    if height is not None and not (math.isfinite(height) and height > 0):
        raise ValueError("Height must be a positive number")
    if outline:
        if height is not None:
            raise ValueError("An outline sets its own aspect ratio. Specify only width.")
        frames = list(silhouettes(outline, holes="reject"))
        if len(frames) != 1:
            raise ValueError("The board needs one connected silhouette")
        pts = coordinates(frames[0])
        return sh.Polygon((pts-pts.min(0))*width/np.ptp(pts[:, 0]))
    return sh.box(0., 0., width, height if height is not None else width)


@dataclass
class Design:
    board: object
    faces: np.ndarray
    anchors: tuple
    svg: str
    measurements: dict

    def display(self):
        return dict(preview=preview(self.board, self.faces, self.anchors),
                    measurements=self.measurements, svg=self.svg)


def finish(board, anchors=(), seed=37, pattern="grown", refine=0):
    faces = board.faces
    info = dict(seed=int(seed), pattern=pattern, highlights=len(anchors))
    if refine:
        from .repair import repair
        faces, info["edits"] = repair(board, budget=refine, anchors=anchors)
    if pattern == "tabs":
        from .tabs import add_tabs
        faces, counts = add_tabs(board, faces, anchors=anchors, seed=seed)
        info.update(counts)
    elif pattern == "branches":
        from .branches import branch
        faces, counts = branch(board, faces, anchors=anchors, seed=seed)
        info.update(counts)
    elif pattern != "grown":
        raise ValueError("Choose branches, grown or tabs")
    svg = export_svg(board, faces)
    info.update(readback(svg, len(faces)))
    info.update(summary(board, faces))
    return Design(board, faces, anchors, svg, info)


def generate(shapes, region, count=36, seed=37, pattern="grown", highlights=4,
             upright=False, model=None, refine=0, steps=210):
    if not (isinstance(count, int) and count >= len(shapes) > 0):
        raise ValueError(f"Choose at least {len(shapes)} pieces for {len(shapes)} shapes")
    if highlights is None:
        highlights = max(len(shapes), round(.24*count))
    if highlights < 0:
        raise ValueError("Use zero or more highlighted shapes")
    if region.area <= 0 or np.prod(region.bounds[2:])/region.area > 20.:
        raise ValueError("This outline is too thin. Try a fuller silhouette.")
    if model is None:
        model = Field()
    layout = pack(shapes, region, count, seed, upright=upright, steps=steps)
    board, anchors = illustrated(layout, model, highlights)
    return finish(board, anchors, seed, pattern, refine)


def make(paths, count=36, width=180., height=None, outline=None, seed=37, pattern="grown",
         highlights=4, upright=False, inverse=False, holes="fill", weights=None, refine=0):
    shapes = read_shapes(paths, inverse=inverse, holes=holes)
    region = domain(width, height, outline)
    return generate(shapes, region, count=count, seed=seed, pattern=pattern,
                    highlights=highlights, upright=upright, model=Field(weights), refine=refine)
