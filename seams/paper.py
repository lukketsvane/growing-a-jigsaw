"""Lightweight CPU entry point for the paper's learned placement and path model."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely as sh

from .board import Board
from .competition import draw
from .design import Design
from .drawing import export_svg, readback
from .metrics import allocation, summary, width_mask
from .pack import pack
from .potential import Potential
from .predict import Field
from .siting import Value

# Values from results/study/models.json at 382e67e. Loading requires no pickle or torch.
WEIGHTS = {
    "arm-clean-1441.npz": "3aad6367c2d91ea9975a39edd9b110ed6d78be5027bbe1aab84d3065ef3c3c1d",
    "site-initial-1441.npz": "99af6eb8731c51fe8c91d70f57d16d0f6d680c8e601e14cd0b91fb187f1b8726",
    "site-energy-1441.npz": "648a92a04f11c2fa93256e9a37e1c277ae552439a4017d132b725e17967aa890",
}


class PaperModel:
    """The frozen 'both' arm on new drawings, with no later edits to the seams."""

    def __init__(self, directory):
        root = Path(directory)
        for name, expected in WEIGHTS.items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Different weights in {name}")
        self.assign = Value(
            root / "site-initial-1441.npz", penalty=0.2, quality=0.5, normalise=0.0
        )
        self.refine = Potential(
            root / "site-energy-1441.npz",
            weight=0.05,
            quality=0.5,
            keep=0.25,
            log=0.0,
            steps=34,
        )
        self.model = Field(root / "arm-clean-1441.npz")

    def __call__(self, shapes, region, count=36, seed=9, upright=True):
        if not shapes or count < max(2, len(shapes)):
            raise ValueError("Use at least two pieces and one piece per silhouette")
        placed = pack(
            shapes,
            region,
            count,
            seed,
            upright=upright,
            steps=88,
            initial=self.assign,
            refine=self.refine,
        )
        result = draw(placed, self.model)
        svg = export_svg(result)
        info, faces, frame = readback(svg, count, like=result.faces)
        board = Board(faces, result.targets, result.openings, result.names, frame)
        kept = sh.area(sh.intersection(faces, board.targets))
        retention = kept / sh.area(board.targets)
        iou = kept / (sh.area(faces) + sh.area(board.targets) - kept)
        # Blue is for display only. Each outline was free to move during growth.
        show = tuple(
            int(i)
            for i in np.argsort(-iou, kind="stable")[: max(1, round(0.24 * count))]
        )
        widths = width_mask(faces)
        shares, _ = allocation(board)
        owners = np.array([o.owner for o in board.openings], int)
        donor = ((shares >= 0.75) & widths[None, :]).any(axis=1)
        passed = donor & (retention[owners] >= 0.9) & widths[owners]
        info.update(
            summary(board),
            pattern="paper",
            seed=int(seed),
            highlights=len(show),
            robust=int(passed.sum()),
            upright=bool(upright),
        )
        return Design(board, faces, show, svg, info)
