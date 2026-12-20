"""Disk footprints at physical scale with a short, connected terminal tip.

The centres are half way between pixel centres, on a lattice of stride two.
Horizontal and vertical strips give an exact discrete disk on that lattice.
Four supported rings cover all radii seen at training time. We also include
the innermost and outermost choices to make the finite range explicit.
"""

import torch
import torch.nn.functional as F

from scripts.routes import propagate

# Each entry lists one or two centred rectangles in units of *half* the
# side length. Add a ring at distance sqrt(d2) from the centre.
RINGS = (
    (0.50, 1, 1),
    (2.50, 2, 1),
    (4.50, 2, 2),
    (6.50, 3, 1),
    (8.50, 3, 2),
    (12.50, 3, 3),
)


def box(x, h, w, erode):
    if erode:
        return -F.max_pool2d(-x, (2 * h, 2 * w), stride=2, padding=(h - 1, w - 1))
    return F.max_pool2d(x, (2 * h - 1, 2 * w - 1), stride=1, padding=(h - 1, w - 1))


def reduce_disk(x, radius, erode):
    """Exact for radii in [sqrt(.5), sqrt(12.5)) on a rectangular sheet.

    Radius is a tensor with one value per sheet and drawing. Membership is
    clipped to the sheet. Use this at the same lattice phase in both directions.
    """
    if not erode:
        x = F.interpolate(x, scale_factor=2)
    op = torch.minimum if erode else torch.maximum
    out = None
    for d2, h, w in RINGS[:-1]:
        t = box(x, h, w, erode)
        if h != w:
            t = op(t, box(x, w, h, erode))
        if out is None:
            out = t
        else:
            out = torch.where(radius.square() >= d2, op(out, t), out)
    return out


def rooted_disk(m, source, radius, steps=32, tip=0):
    """One disk chain with an optional point path from its final footprint."""
    if m.shape[-2] % 2 or m.shape[-1] % 2:
        raise ValueError("Both dimensions must be even")
    cap = reduce_disk(m, radius, True)
    avg = F.avg_pool2d(source, 2)
    idx = avg.flatten(2).argmax(-1, keepdim=True)
    roots = torch.zeros_like(avg, dtype=torch.bool).flatten(2)
    roots.scatter_(2, idx, True)
    b = propagate(cap, roots.reshape_as(avg), steps)
    out = reduce_disk(b, radius, False)
    for _ in range(tip):
        out = torch.minimum(m, F.max_pool2d(out, 3, 1, 1))
    return out


def scaled_field(m, x, spec):
    # Channel 9 is a radius of 1.625 mm, divided by one tenth of the pitch.
    # A small offset accounts for the extent of the square sample.
    r = (x[:, :, 9, :1, :1] * 3.2 * spec.disk + spec.extra).clamp(1.59, 3.40)
    return rooted_disk(m, x[:, :, 0], r, spec.steps, spec.tip)
