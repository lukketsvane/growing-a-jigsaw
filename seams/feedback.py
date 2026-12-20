"""Deployment version of the feedback layer. No PyTorch dependency.

Messages use the same local windows as the score network, with a global
top-two reduction over the candidates covering each location.
"""

import cv2
import numpy as np


def rival(panel, values, missing=-1.0e6):
    top = np.full(panel.shape, missing, np.float32)
    second = top.copy()
    winner = np.full(panel.shape, -1, np.int32)
    for i, (v, value) in enumerate(zip(panel.views, values)):
        k = v.rect
        second[k] = np.maximum(second[k], np.minimum(top[k], value))
        winner[k][value > top[k]] = i
        np.maximum(top[k], value, out=top[k])
    return [
        np.where(winner[v.rect] == i, second[v.rect], top[v.rect])
        for i, v in enumerate(panel.views)
    ]


def rooted(m, distance, large, steps, absolute=False):
    """Erosion, widest paths, dilation. The grid consists of 2 by 2 tiles."""
    h, w = m.shape
    if h % 2 or w % 2:
        # Match the even shape used by the training operator while keeping
        # the added strip out of both the bottleneck and root calculation.
        pad = ((0, h % 2), (0, w % 2))
        m = np.pad(m, pad, constant_values=1.0e6)
        distance = np.pad(distance, pad, constant_values=-1.0e6)
    k = 6 if large else 4
    sentinel = np.inf if absolute else 1.0e6
    cap = cv2.erode(
        m, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=sentinel
    )[1::2, 1::2]
    d = distance.reshape(cap.shape[0], 2, cap.shape[1], 2)
    root = d.mean(axis=(1, 3)).argmax()
    reach = np.full(cap.shape, -sentinel, cap.dtype if absolute else np.float32)
    reach.flat[root] = cap.flat[root]
    for _ in range(steps):
        reach = np.minimum(
            cv2.dilate(reach, None, borderType=cv2.BORDER_CONSTANT, borderValue=-sentinel), cap
        )
    dense = reach.repeat(2, 0).repeat(2, 1)
    return cv2.dilate(
        dense,
        np.ones((k - 1, k - 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=-sentinel,
    )[:h, :w]


def _probability(value):
    return 1.0 / (1.0 + np.exp(np.clip(-value / 0.019, -60.0, 60.0)))


def messages(panel, x, z, origin, mode, horizon):
    change = [np.clip((a - b) / 0.30, -1.0, 1.0) for a, b in zip(z, origin)]
    if not mode:
        for a in change:
            yield np.stack([a, *([np.zeros_like(a)] * 7)])
        return
    m = [a - b for a, b in zip(z, rival(panel, z))]
    r = m if mode == 2 else [rooted(a, b[0], b[9, 0, 0] > 0.625, horizon) for a, b in zip(m, x)]
    other = rival(panel, r)
    if mode != 3:
        pressure, budgets, needs = [], [], []
        for view, path, alt in zip(x, r, other):
            ink = view[0] > 0
            coverage = _probability(path)[ink].sum() / max(1, int(ink.sum()))
            weight = np.float32(np.clip((0.96 - coverage) / 0.23, 0.0, 1.0))
            pressure.append(np.full_like(path, weight))
            budgets.append(weight * ink)
            needs.append(view[3] * _probability(-alt))
        claims, missing = rival(panel, budgets, 0.0), rival(panel, needs, 0.0)
    for i, d in enumerate(change):
        first = [d] + [np.clip(a[i] / 0.15, -1.0, 1.0) for a in (m, r, other)]
        more = (
            [np.zeros_like(d)] * 4 if mode == 3 else [pressure[i], claims[i], needs[i], missing[i]]
        )
        yield np.stack([*first, *more])


def update(panel, views, model):
    """Tied updates on a variable-sized set of score crops."""
    x = [v.astype(np.float32) / 127.0 for v in views]
    z = origin = [0.75 * v[10 if model.prior else 0] for v in x]
    for k in range(model.rounds):
        extra = messages(panel, x, z, origin, model.mode, model.horizon)
        next_scores = [model.forward(np.concatenate([view, msg])) for view, msg in zip(x, extra)]
        z = (
            next_scores
            if not k
            else [model.retain * a + (1.0 - model.retain) * b for a, b in zip(z, next_scores)]
        )
    return z
