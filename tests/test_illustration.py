"""Artists should be able to retrieve the drawings, together and separately."""

from pathlib import Path

import numpy as np
import pytest
import shapely as sh
from threadpoolctl import threadpool_limits

from seams.design import make
from seams.drawing import readback
from seams.metrics import width_mask
from seams.shapes import silhouettes

ROOT = Path(__file__).resolve().parents[1]
ROCK = ROOT / "examples" / "rock"


def test_physical_svg_units(tmp_path):
    file = tmp_path / "postcard.svg"
    file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="70mm" height="35mm" '
        'viewBox="0 0 70 35"><rect width="70" height="35"/></svg>'
    )
    (shape,) = silhouettes(file)
    assert shape.bounds[2] / shape.bounds[3] == pytest.approx(2, abs=0.02)


def test_lifted_pieces_are_the_actual_partition():
    with threadpool_limits(limits=1):
        art = make(
            [ROCK], count=36, width=304.8, seed=9, pattern="branches", highlights=None, upright=True
        )
    data = art.display()["preview"]
    assert len(data["tiles"]) == 36
    assert data["face"] == [data["tiles"][k] for k in data["selected"]]
    assert {art.board.names[k] for k in art.anchors} == {"a", "b", "f"}
    assert art.measurements["joints"] > 0
    q = list(art.anchors)
    assert np.all(sh.equals_exact(art.faces[q], art.board.faces[q], tolerance=1.0e-10))
    _, faces, _ = readback(art.svg, 36, like=art.faces)
    assert width_mask(faces).all()
    target = art.board.targets[q]
    iou = sh.area(sh.intersection(target, faces[q])) / sh.area(sh.union(target, faces[q]))
    assert min(iou) >= 0.72
