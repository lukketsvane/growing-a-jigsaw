"""Compete for a board, project the winning regions, audit the polygons."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .board import Board
from .field import CLIP, Atlas
from .grow import _render, _support
from .predict import Field
from .trace import main_components, trace


def bids(panel, model, layout=None):
    """High score wins. Analytical rules share the same scale and projection."""
    if getattr(model, "collective", False):
        from .feedback import update

        views = [panel.channels(i) for i in range(len(panel.views))]
        if model.prior:
            from .bridges import plan

            proposals = plan(layout, panel, model.prior)
            views = [np.concatenate([a, b]) for a, b in zip(views, proposals)]
        if getattr(model, "transport", False):
            from .confluence import communicate

            yield from communicate(panel, views, model)
            return
        yield from update(panel, views, model)
        return
    if getattr(model, "prior", False):
        from .bridges import plan

        for i, prior in enumerate(plan(layout, panel, model.prior)):
            yield model(np.concatenate([panel.channels(i), prior]))
        return
    if isinstance(model, str):
        rule, _, arg = model.partition("/")
        strength = float(arg or 1.0)
        if rule not in {"distance", "hull", "exclusion"}:
            raise ValueError(f"Unknown rule {rule}")
    for i, v in enumerate(panel.views):
        if not isinstance(model, str):
            yield model(panel.channels(i))
        else:
            d = CLIP * v.distance
            if rule == "hull":
                d = d + strength * np.minimum(d, 0.0) * v.hollow
            elif rule == "exclusion":
                d = d - strength * v.stroke
            yield d


def _reference_piece(poly, pitch):
    """Blunt very long points while retaining the silhouette near its core."""
    r = min(1.70, 0.098 * pitch)
    outline = poly.buffer(0.05 * r, quad_segs=8)
    core = outline.buffer(-r, quad_segs=8)
    if core.geom_type != "Polygon" or core.is_empty:
        return poly
    return outline.intersection(core.buffer(r + min(1.66, 0.065 * pitch), quad_segs=10))


def contest(layout, panel, values, anchors=(), factor=3):
    """Interpolate scalar scores before selecting a face, never class IDs."""
    h, w = panel.shape
    shape = factor * h, factor * w
    step = panel.step / factor
    inside = (
        np.ones(shape, bool) if panel.inside.all() else _render(layout.domain, shape, step)[0] > 0
    )
    labels = np.full(shape, -1, np.int32)
    locked = np.full(shape, -1, np.int32)
    best = np.full(shape, -np.inf, np.float32)
    for i, raw in enumerate(values):
        if i in anchors:
            outline = _reference_piece(layout.targets[i], panel.pitch)
            if outline.geom_type != "Polygon" or outline.is_empty:
                outline = layout.targets[i]
            locked[_render(outline, shape, step)[0] > 0] = i
            continue
        a, b = panel.views[i].rect
        region = np.s_[factor * a.start : factor * a.stop, factor * b.start : factor * b.stop]
        score = cv2.resize(raw, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        use = score > best[region]
        labels[region][use] = i
        best[region][use] = score[use]
    if (inside & (labels < 0)).any():
        missing = labels < 0
        if missing.all():
            raise ValueError("No free shapes left")
        near = distance_transform_edt(missing, return_indices=True, return_distances=False)
        labels[missing] = labels[tuple(p[missing] for p in near)]
    labels[~inside] = -1
    locked[~inside] = -1
    labels[locked >= 0] = locked[locked >= 0]
    return labels, step, locked


def project(
    layout,
    labels,
    step,
    locked,
    anchors=(),
    neck=1.84,
    smooth=0.037,
    soften=False,
    tip=None,
    release=True,
):
    count = len(layout.targets)
    pitch = np.sqrt(layout.area / count)
    samples = pitch / step.mean()
    inside = labels >= 0
    free = locked < 0
    labels = main_components(labels, count)
    if neck:
        radius = min(neck, 0.104 * pitch) / np.mean(step)
        for _ in range(2):
            if tip is not None:
                from .release import supported

                labels = supported(labels, count, radius, tip / np.mean(step))
            else:
                labels = _support(labels, count, radius)
            if anchors and not soften:
                lost = np.isin(labels, anchors) & free
                if lost.any():
                    near = distance_transform_edt(
                        lost | ~free | ~inside, return_indices=True, return_distances=False
                    )
                    labels[lost] = labels[tuple(p[lost] for p in near)]
                labels[~free] = locked[~free]
    repaired = False
    try:
        faces, domain = trace(labels, count, step, sigma=samples * smooth, anchors=anchors)
    except ValueError as exc:
        if not release or anchors or "multiple rings" not in str(exc):
            raise
        from .release import open_rings

        labels = open_rings(labels, count, (neck or 1.84) / np.mean(step))
        repaired = True
        faces, domain = trace(labels, count, step, sigma=samples * smooth)
    board = Board(faces, layout.targets, layout.openings, layout.names, domain)
    board.audit()
    board.opened_ring = repaired
    return board


def draw(
    layout,
    model=None,
    anchors=(),
    panel=None,
    factor=3,
    neck=1.84,
    smooth=0.037,
    tip=None,
    release=True,
):
    if model is None:
        model = Field()
    if panel is None:
        panel = Atlas(layout)
    x = contest(layout, panel, bids(panel, model, layout), anchors, factor)
    return project(layout, *x, anchors=anchors, neck=neck, smooth=smooth, tip=tip, release=release)
