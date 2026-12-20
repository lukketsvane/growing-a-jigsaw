"""Deployment and proposal contracts, independent of large data files."""
from pathlib import Path
import cv2
import numpy as np
import pytest
import shapely as sh
from scipy.sparse.csgraph import dijkstra
from threadpoolctl import threadpool_limits

from seams.corridors import grid, nearest_other
from seams.competition import draw
from seams.design import make
from seams.drawing import readback
from seams.field import Atlas
from seams.pack import pack, Layout
from seams.board import Opening
from seams.predict import Field
from seams.shapes import read_shapes, silhouettes
from scripts.inspection import inspect

ROOT = Path(__file__).resolve().parents[1]
ROCK = ROOT/"examples"/"rock"


@pytest.fixture(autouse=True)
def single_thread():
    old = cv2.getNumThreads()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        yield
    cv2.setNumThreads(old)


@pytest.fixture()
def motif_layout():
    return pack(read_shapes([ROCK]), sh.box(0, 0, 99., 99.), 9, 17, steps=32)


@pytest.mark.parametrize("count", (2, 3, 5, 6, 8, 11, 17))
def test_exclusion_by_bit_equals_exhaustive_search(count):
    rng = np.random.default_rng(42+count)
    area = np.ones((13, 17), dtype=bool)
    area[5, :] = False
    graph = grid(.25+rng.random(area.shape), area)
    points = rng.permutation(np.flatnonzero(area))
    sources = points[:2*count]
    labels = np.tile(np.arange(count), 2)
    query = np.r_[points[:33], 5*area.shape[1]]
    forbidden = rng.integers(count, size=len(query))
    paths, best = nearest_other(graph, sources, labels, query, forbidden, count)
    costs = dijkstra(graph, indices=sources)[:, query]
    costs[labels[:, None] == forbidden] = np.inf
    np.testing.assert_allclose(best, costs.min(axis=0))
    for k, path in enumerate(paths):
        if not np.isfinite(best[k]):
            assert path is None
            continue
        assert path[0] == query[k]
        found, = np.flatnonzero(path[-1] == sources)
        assert labels[found] != forbidden[k]
        length = sum(graph[i, j] for i, j in zip(path[:-1], path[1:]))
        assert length == pytest.approx(best[k])


def test_transpose_and_anonymous_competition(motif_layout):
    layout = motif_layout
    n = len(layout.targets)
    p = np.random.default_rng(82).permutation(n)
    inv = p.argsort()
    ops = [Opening(int(inv[a.owner]), a.path, a.radius, a.height) for a in layout.openings]
    flip = Layout(layout.targets[p], ops, "".join(layout.names[k] for k in p),
                  layout.domain, layout.centers[p], layout.area, layout.coverage)
    left, right = Atlas(layout), Atlas(flip)
    for i, k in enumerate(p):
        # The candidate and rival features cannot depend on the input index.
        np.testing.assert_allclose(left.channels(k), right.channels(i), atol=1)


def test_weight_forward():
    torch = pytest.importorskip("torch")
    from scripts.network import from_numpy
    model = Field()
    other = from_numpy(ROOT/"seams"/"field.npz").eval()
    if model.collective:
        from tests.test_feedback import parity
        parity(model, other)
        return
    rng = np.random.default_rng(7)
    for size in [(24, 28), (32, 32), (95, 106)]:
        x = rng.integers(-127, 128, (12 if model.prior else 10, *size), dtype=np.int8)
        x_pad = np.pad(x, ((0, 0), (0, -size[0] % 4), (0, -size[1] % 4)))
        with torch.no_grad():
            y = other(torch.from_numpy(x_pad[None]).float()/127.).numpy()
        np.testing.assert_allclose(model(x), y[0, :size[0], :size[1]], atol=2.e-5)


def test_topology_of_drawing(motif_layout):
    board = draw(motif_layout)
    check = inspect(board)
    assert check["n"] == check["pieces"] == 9
    assert check["difference"] < 1.e-6
    assert check["robust"] <= check["intact"] <= check["single"] <= check["gaps"]
    assert check["width_mm"] == pytest.approx(99.)
    assert 0. <= check["free_1000"] <= check["free_500"] <= 360.+1.e-6


def test_artist_result_and_readback_reject_repeats():
    art = make([ROCK/"figure.svg"], count=9, width=128., height=105., seed=9,
               pattern="tabs", upright=True, highlights=2)
    assert 0 < len(art.anchors) <= 2
    assert readback(art.svg, 9)["height_mm"] == pytest.approx(105.)
    curve = next(x for x in art.svg.splitlines() if "<path" in x)
    with pytest.raises(ValueError, match="Overlapping"):
        readback(art.svg.replace(curve, curve+"\n"+curve, 1), 9)
    with pytest.raises(ValueError):
        readback(art.svg, 10)


def test_single_colour_and_holes(tmp_path):
    ink = np.full((32, 32), 255, np.uint8)
    file = tmp_path/"test.png"
    file.write_bytes(cv2.imencode(".png", ink)[1].tobytes())
    with pytest.raises(ValueError, match="foreground"):
        list(silhouettes(file))
    ink[4:26, 5:25] = 0
    ink[10:20, 10:20] = 255
    file.write_bytes(cv2.imencode(".png", ink)[1].tobytes())
    with pytest.raises(ValueError, match="hole"):
        list(silhouettes(file, holes="reject"))
    single, = silhouettes(file)
    assert len(single.interiors) == 0
