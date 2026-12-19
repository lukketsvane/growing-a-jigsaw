"""NumPy inference. The released checkpoint contains numerical arrays only."""
import hashlib
from pathlib import Path
import numpy as np


def expand(x, basis):
    if basis == 0:
        return x
    # Distances to geometric thresholds, with separate scales for the
    # uncertain band on each side. All are computed from the coarse sketch.
    gap = np.column_stack([x[:, 14]-.65, x[:, 17]-.65, 3.625-x[:, 19],
                           x[:, 16]+.06, x[:, 16], .025-x[:, 15]])
    band = np.array([.025, .025, .25, .003, .003, .12], np.float32)
    if basis == 2:
        # Keep the two overlap estimates, but aggregate the other alarms
        # across both sides. Retain the same soft threshold bands.
        x = x[:, [0, 7, 14, 15, 16, 17, 18, 19, 20, 33, 40, 41, 43]]
    if basis == 3:
        # A compact adherence model using raster evidence alone.
        x = x[:, [0, 7, 14, 15, 16, 17, 18, 19]]
    return np.column_stack((x, np.tanh(gap/band), np.tanh(gap/(4*band)),
                            np.clip(gap[:, 4]/.06, -1., 0.)))


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x, -40., 40.)))


class Ranker:
    def __init__(self, path=None, expected=None):
        if path is None:
            path = Path(__file__).with_name("ranker.npz")
        if expected and hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Checkpoint digest mismatch")
        with np.load(path, allow_pickle=False) as z:
            if int(z["format"]) != 1:
                raise ValueError("Unknown format")
            self.basis = int(z["basis"])
            self.kind = int(z["kind"])
            self.mu = z["mu"]
            self.sd = z["sd"]
            self.layers = [(z[f"w{j}"], z[f"b{j}"]) for j in range(int(z["depth"]))]
            if any(not np.isfinite(z[k]).all() for k in z.files):
                raise ValueError("Invalid parameter")

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        h = np.clip((expand(x, self.basis)-self.mu)/self.sd, -6., 6.)
        for k, (w, b) in enumerate(self.layers):
            h = h @ w.T+b
            if k+1 < len(self.layers):
                h = h*sigmoid(h)
        if self.kind == 2:
            change = x[:, (0, 7)]/.06 + h[:, 1:]*.075
            return sigmoid(h[:, 0]) * np.clip(1.+change.min(axis=1), 0., 1.)
        if self.kind == 3:
            return sigmoid(h).mean(axis=1)
        if self.kind == 4:
            return h[:, 0]
        return sigmoid(h[:, 0])
