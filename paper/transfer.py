"""Show a recorded width failure and the first upright 100-piece transfer."""

import numpy as np
import shapely as sh

from paper.ink import CLAY, FOG, PALE, RED, WASH, WHITE, B, K, Plate, W, mapping
from scripts.reproduce import measure, replay
from scripts.study_cases import job
from seams.board import masks
from seams.metrics import allocation, width_mask


def counted(b):
    ink = sh.area(sh.intersection(b.faces, b.targets)) / sh.area(b.targets)
    shares, _ = allocation(b)
    sound = width_mask(b.faces)
    owner = np.array([o.owner for o in b.openings])
    return (
        ((shares >= 0.75) & sound[None, :]).any(axis=1)
        & (ink[owner] >= 0.9)
        & sound[owner]
    )


def check(seed):
    original, b, stats, _, diff = replay(seed=seed)
    assert not diff, diff
    print(seed, stats["width"], stats["robust"], stats["gaps"])
    return original, b


def width_example():
    _, b = check(724000)
    bad = np.flatnonzero(~width_mask(b.faces))
    assert len(bad) == 2
    for i in bad:
        f = b.faces[i]
        inner = sh.buffer(f, -0.125, quad_segs=12)
        core = sh.buffer(inner, -1.5, quad_segs=12)
        cover = sh.buffer(core, 3.5, quad_segs=12)
        print(
            "Face",
            i + 1,
            inner.geom_type,
            core.geom_type,
            inner.difference(cover).area,
            f.bounds,
        )
    i = bad[0]
    f = b.faces[i]
    inner = sh.buffer(f, -0.125, quad_segs=12)
    core = sh.buffer(inner, -1.5, quad_segs=12)
    cover = sh.buffer(core, 3.5, quad_segs=12)
    p = Plate("narrow", 127.0)
    dims = np.array(f.bounds)
    for k, label in enumerate(
        ["Exported piece", "Inset by 1.625 mm", "A corner at 4×"]
    ):
        x = 0.6 + k * 136.0
        p.head("abc"[k], x, 9.5, label)
        t = mapping(dims, x, 14, 126, 100, 4)
        if k < 2:
            p.polygon(f, t, K, 0.65, PALE if k else WHITE)
        if k == 0:
            p.polygon(b.targets[i].intersection(f), t, None, 0, "#263854")
            p.polygon(f, t, K, 0.62)
        if k == 1:
            for n, component in enumerate(
                sorted(sh.get_parts(core), key=lambda g: -g.area)
            ):
                p.polygon(component, t, None, 0, B if n == 0 else RED)
        zoom_width = 116 / (t.scale * 4)
        top = dims[1] - 0.65
        right = dims[2] + 0.65
        view = sh.box(right - zoom_width, top, right, top + zoom_width * 91 / 116)
        if k == 1:
            p.polygon(view, t, K, 0.62, None, (2.0, 1.5))
        if k == 2:
            t = mapping(view.bounds, x + 4, 18, 116, 91)
            p.polygon(inner.intersection(cover).intersection(view), t, None, 0, WASH)
            p.polygon(core.intersection(view), t, None, 0, B)
            p.polygon(inner.difference(cover).intersection(view), t, RED, 0.65, RED)
            p.polygon(f.exterior.intersection(view), t, K, 0.82)
            p.polygon(inner.exterior.intersection(view), t, K, 0.39, None, (1.6, 1.3))
            p.polygon(view, t, FOG, 0.36)
            cen = t(inner.difference(cover).centroid.coords)[0]
            p.arrow((x + 93, 74), cen + [-0.6, 5.3], RED, 0.77, 5.0)
            p.text(x + 93, 85, "0.292 mm²", "B", 9.6, RED, "mid")
        dist = 10 if k < 2 else 2
        p.line((x + 4, 122), (x + 4 + dist * t.scale, 122), K, 1.18)
        p.text(x + 8 + dist * t.scale, 125.0, f"{dist} mm", "I", 9.5, K)
    p.finish()


def specimen():
    seed = 724004
    a, b = check(seed)
    after, corrected, _ = measure(a, True)
    passed = counted(b)
    final = counted(after)
    assert (passed.sum(), final.sum(), len(final)) == (204, 227, 240)
    assert np.all(~passed | final) and width_mask(after.faces).all()
    print("New successes", corrected["added"])
    p = Plate("hundred", 452)
    drawings, _, _, _, _ = job("mix100", seed)
    for i, shape in enumerate(drawings):
        f = shape.polygon
        t = mapping(f.bounds, i * (W / 10), 0, W / 10, 40, 2.4)
        p.polygon(f, t, None, 0, K)
    t = mapping(b.domain.bounds, 0, 50, W, W, 1.25)
    for i, f in enumerate(b.faces):
        p.polygon(f.intersection(b.targets[i]), t, None, 0, "#263854")
    for f in b.faces:
        p.polygon(f, t, K, 0.5)
    windows, _ = masks(b)
    for k in np.flatnonzero(~passed):
        p.polygon(windows[k], t, RED, 0.76, CLAY if final[k] else RED)
    p.polygon(b.domain, t, K, 0.98)
    p.finish()


if __name__ == "__main__":
    width_example()
    specimen()
