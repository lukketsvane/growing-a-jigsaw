"""CPU forward pass for the variable-size set model. No training runtime needed."""

from pathlib import Path

import numpy as np


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _conv(x, layer, stride=1):
    matrix, bias = layer
    if matrix.shape[0] == x.shape[2]:
        return x @ matrix + bias
    a = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(a, (3, 3), (0, 1))[::stride, ::stride]
    h, w = view.shape[:2]
    features = np.ascontiguousarray(view.transpose(0, 1, 3, 4, 2)).reshape(h * w, -1)
    return _silu((features @ matrix + bias).reshape(h, w, -1))


def _skip(a, b):
    return np.concatenate([a, b.repeat(2, 0).repeat(2, 1)], axis=2)


class Field:
    def __init__(self, path=None):
        path = Path(path) if path else Path(__file__).with_name("field.npz")
        with np.load(path, allow_pickle=False) as z:
            if int(z["format"]) not in (1, 2, 3, 4, 5):
                raise ValueError("Unsupported field version")
            self.transport = int(z["format"]) == 5
            self.collective = int(z["format"]) in (4, 5)
            self.prior = int(z["prior"]) if self.collective else int(z["format"]) - 1
            if self.transport:
                self.mode = int(z["mode"])
                self.horizon = int(z["horizon"])
                self.toll = float(z["toll"])
                if (
                    self.mode not in range(6)
                    or self.prior not in range(3)
                    or not 1 <= self.horizon <= 128
                    or not 0 <= self.toll <= 1
                ):
                    raise ValueError("Invalid transport configuration")
            elif self.collective:
                self.mode = int(z["mode"])
                self.horizon = int(z["horizon"])
                self.rounds = int(z["rounds"])
                self.retain = float(z["retain"])
                if (
                    self.mode not in range(4)
                    or self.prior not in range(3)
                    or not 1 <= self.horizon <= 128
                    or not 1 <= self.rounds <= 8
                    or not 0 <= self.retain < 1
                ):
                    raise ValueError("Invalid feedback configuration")
            self.blind = bool(z["blind"])
            self.width = w = int(z["width"])
            self.layers = []
            features = (12 if self.prior else 10) + (
                8 if self.collective and not self.transport else 0
            )
            mix = 3 * w + (8 if self.transport else 0)
            shapes = [
                (features, w),
                (w, w),
                (w, 2 * w),
                (2 * w, 2 * w),
                (2 * w, 2 * w),
                (mix, w),
                (2 * w, w),
                (w, 1),
            ]
            if self.transport:
                shapes.append((3 * w, 3))
            for i, (n, out) in enumerate(shapes):
                k = 1 if i >= 7 else 3
                a, b = z[f"w{i}"], z[f"b{i}"]
                if a.shape != (out, n, k, k) or b.shape != (out,):
                    raise ValueError("Wrong layer shape")
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError("Invalid parameter")
                matrix = np.ascontiguousarray(a.transpose(2, 3, 1, 0)).reshape(-1, out)
                self.layers.append((matrix, b))

    def __call__(self, channels):
        if self.collective:
            raise ValueError("This checkpoint scores the whole set together. Use competition.draw.")
        return self.forward(channels.astype(np.float32) / 127.0)

    def forward(self, channels):
        x = channels.transpose(1, 2, 0)
        if self.blind:
            x[..., [3, 6]] = 0.0
        h, w = x.shape[:2]
        if h % 4 or w % 4:
            x = np.pad(x, ((0, -h % 4), (0, -w % 4), (0, 0)))
        l = self.layers
        a = _conv(x, l[0])
        b = _conv(a, l[1], 2)
        c = _conv(_conv(_conv(b, l[2], 2), l[3]), l[4])
        d = _conv(_skip(b, c), l[5])
        e = _conv(_skip(a, d), l[6])
        y = 0.75 * x[..., 10 if self.prior else 0] + 0.48 * np.tanh(_conv(e, l[7])[..., 0])
        return y[:h, :w]
