"""Supervise changed pixels with exact post-fit corrections on training drawings alone."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from threadpoolctl import threadpool_limits

from scripts.synthetic import read_layout
from seams.competition import Field, draw
from seams.correction import improve
from seams.field import Atlas


def label(faces, shape, step):
    grid = np.full(shape, -1, np.int32)
    y, x = (np.arange(k) + 0.5 for k in shape)
    for i, p in enumerate(faces):
        a, b, c, d = np.asarray(p.bounds) / np.tile(step, 2)
        r = slice(max(0, int(b)), int(d) + 1)
        s = slice(max(0, int(a)), int(c) + 1)
        inside = sh.intersects_xy(p, x[s][None, :] * step[0], y[r][:, None] * step[1])
        grid[r, s][inside] = i
    if np.any(grid < 0):
        raise ValueError("An exported face left an unassigned cell")
    return grid.astype("u1")


def sample(path, field):
    src = read_layout(path)
    panel = Atlas(src)
    board = draw(src, field, panel=panel)
    revised, meta = improve(board)
    after = label(revised, panel.shape, panel.step)
    before = label(board.faces, panel.shape, panel.step) if meta["added"] > 0 else after
    return np.stack([before, after]), meta["added"]


def teach(root, weights, key):
    import hashlib

    field = Field(weights)
    files = sorted((root / "packs" / key).glob("*.npz"))
    if not files:
        raise ValueError("No training packs")
    rows = []
    delta = []
    seeds = []
    for i, f in enumerate(files):
        y, success = sample(f, field)
        rows.append(y)
        delta.append(success)
        seeds.append(int(f.stem))
        if (i + 1) % 32 == 0:
            print(i + 1, int(sum(delta)), flush=True)
    labels = np.array(rows)
    print(
        "boards",
        len(labels),
        "edits",
        sum(delta),
        "grids changed",
        int(sum(np.any(v[0] != v[1]) for v in rows)),
        "pixels",
        int((labels[:, 0] != labels[:, 1]).sum()),
    )
    np.savez_compressed(
        root / "tensors" / key / "tutor.npz",
        labels=labels,
        delta=delta,
        seeds=seeds,
        checkpoint=hashlib.sha256(weights.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work"))
    p.add_argument("--weights", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        teach(args.root, args.weights, "train-3")


def advice(scores, labels, spec, progress):
    """Distinguish generic self-distillation from copying a specific correction."""
    import torch.nn.functional as F

    teacher = labels[:, 1 - spec.copy].long()
    before = labels[:, 0].long()
    new = labels[:, 1].long()
    change = before != new
    # A halo around the accepted move supplies both banks of the new seam.
    if spec.halo:
        change = F.max_pool2d(change.float()[:, None], 2 * spec.halo + 1, 1, spec.halo)[:, 0]
    else:
        change = change.float()
    loss = F.cross_entropy(scores / spec.distill, teacher, reduction="none")
    mass = (loss * change).sum() / change.sum().clamp_min(1.0)
    fade = 1.0 - progress * 0.91 if spec.fade else 1.0
    return fade * (spec.replay * mass + spec.trace * loss.mean())
