"""NumPy/OpenCV implementation of the learned bidirectional field on local crops."""

import cv2
import numpy as np

from .feedback import rival
from .predict import _conv, _skip


def diffuse(cap, start, steps, toll):
    value = start
    for _ in range(steps):
        new = cv2.dilate(value, None, borderType=cv2.BORDER_CONSTANT, borderValue=-10.0)
        value = np.maximum(value, np.minimum(cap, new - toll))
    return value


def forward(data, layers, prior):
    xy = data.transpose(1, 2, 0)
    h, w = xy.shape[:2]
    xy = np.pad(xy, ((0, -h % 4), (0, -w % 4), (0, 0)))
    a = _conv(xy, layers[0])
    b = _conv(a, layers[1], 2)
    c = _conv(_conv(_conv(b, layers[2], 2), layers[3]), layers[4])
    mid = _skip(b, c)
    heads = _conv(mid, layers[8]).transpose(2, 0, 1)

    def pair(j):
        return xy[:, :, j].reshape(xy.shape[0] // 2, 2, xy.shape[1] // 2, 2)

    base = 10 if prior else 0
    return (
        xy[:, :, base],
        a,
        mid,
        heads,
        pair(0).mean((1, 3)),
        pair(6).max((1, 3)),
        pair(base).mean((1, 3)),
    )


def communicate(panel, views, model):
    from types import SimpleNamespace

    boxes = []
    data = []
    for v, z in zip(panel.views, views):
        out = forward(z.astype(np.float32) / 127.0, model.layers, model.prior)
        data.append(out)
        row = []
        for sl, n in zip(v.rect, out[4].shape):
            start = sl.start or 0
            if start % 2:
                raise ValueError("The half-resolution grids must align")
            row.append(slice(start // 2, start // 2 + n))
        boxes.append(SimpleNamespace(rect=tuple(row)))
    patch = SimpleNamespace(shape=tuple((d + 3) // 4 * 2 for d in panel.shape), views=boxes)
    m = model.mode
    local = [0.75 * v[6] + 0.25 * np.tanh(v[3][0]) for v in data]
    margins = [a - b for a, b in zip(local, rival(patch, local))]
    reach = []
    capacities = []
    for row, gap in zip(data, margins):
        cap = (0.46 * gap + 0.165 * np.tanh(row[3][1])).clip(-0.74, 0.74)
        if m != 4:
            cap = cv2.erode(cap, None, borderType=cv2.BORDER_CONSTANT, borderValue=10.0)
        capacities.append(cap)
        if m in (0, 5):
            reach.append(cap)
            continue
        origin = row[4].argmax()
        start = np.full_like(cap, -0.75)
        start.flat[origin] = cap.flat[origin]
        reach.append(diffuse(cap, start, model.horizon, model.toll))
    other = rival(patch, reach, missing=-0.75)
    back = []
    for i, (row, cap) in enumerate(zip(data, capacities)):
        offer = 0.24 * np.tanh(row[3][2])
        if m != 3:
            offer += 0.46 * (reach[i] - other[i])
        demand = np.where(
            row[5] > 0.125, np.minimum(cap, offer.clip(-0.74, 0.74)), np.float32(-0.75)
        )
        if m == 0:
            back.append(demand)
        elif m == 2:
            back.append(reach[i])
        else:
            back.append(diffuse(cap, demand, model.horizon, model.toll))
    through = [np.minimum(a, b) for a, b in zip(reach, back)]
    threat = rival(patch, through, missing=-0.75)
    for i, (base, fine, mid, _, _, _, coarse) in enumerate(data):
        pressure = np.stack(
            [
                local[i] - 0.75 * coarse,
                margins[i],
                capacities[i],
                reach[i],
                other[i],
                back[i],
                through[i],
                threat[i],
            ],
            axis=2,
        )
        d = _conv(np.concatenate([mid, (5.0 * pressure).clip(-1.0, 1.0)], axis=-1), model.layers[5])
        e = _conv(_skip(fine, d), model.layers[6])
        corrected = 0.75 * base + 0.48 * np.tanh(_conv(e, model.layers[7])[..., 0])
        h, w = views[i].shape[1:]
        yield corrected[:h, :w]
