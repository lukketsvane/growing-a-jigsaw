"""Train candidate ranking networks on the CPU and record held-out performance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from seams.queries import read, board_metrics, orders
from seams.model import Ranker, expand

# (output head, hidden units, include margins, within-query ranking weight)
# 0 = direct utility, 1 = eligibility, 2 = eligibility + residuals,
# 3 = marginal survival at 16 tolerances, 4 = linear score.
TRIALS = {
    "linear": (4, (), 0, 0.),
    "margin-linear": (4, (), 1, 0.),
    "pass": (1, (48, 48), 0, 0.),
    "direct": (0, (48, 48), 0, 0.),
    "rank": (0, (48, 48), 0, .35),
    "survival": (3, (48, 48), 1, 0.),
    "two-head": (2, (48, 48), 0, 0.),
    "correct": (2, (48, 48), 1, 0.),
    "small": (2, (24,), 1, 0.),
    "small-rank": (2, (24,), 1, .35),
    "correct-rank": (2, (48, 48), 1, .35),
    "wide-rank": (2, (96, 64, 32), 1, .35),
    # Second round. Smaller heads and fewer input features.
    "micro": (2, (8,), 3, 0.),
    "sketch": (2, (20,), 3, 0.),
    "sketch-deep": (2, (24, 16), 3, 0.),
    "compact": (2, (16,), 2, 0.),
    "compact-deep": (2, (24, 16), 2, 0.),
    "compact-wide": (2, (48, 32), 2, 0.),
    "short": (2, (24, 16), 1, 0.),
    "narrow": (2, (16, 16), 1, 0.),
}


def train(q, dev, trial, seed, out, steps=2400):
    kind, widths, basis, weight = TRIALS[trial]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    data = expand(q.x.reshape(-1, q.x.shape[-1]), basis).reshape(*q.valid.shape, -1)
    good = data[q.valid].astype(np.float64)
    mu = good.mean(0).astype(np.float32)
    sd = np.maximum(good.std(0), .00001).astype(np.float32)
    features = torch.from_numpy(np.clip((data-mu)/sd, -6., 6.))
    estimate = torch.from_numpy(q.x[:, :, [0, 7]]/.06)
    y = torch.from_numpy(q.y)
    nout = {2:3, 3:16}.get(kind, 1)
    layers = []
    count = data.shape[-1]
    for width in widths:
        layers.extend((nn.Linear(count, width), nn.SiLU()))
        count = width
    layers.append(nn.Linear(count, nout))
    model = nn.Sequential(*layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00012)
    levels = (torch.arange(16)+.5)/16
    tick = time.perf_counter()
    model.train()
    for _ in range(steps):
        ids = torch.from_numpy(rng.integers(len(q.x), size=32))
        h = model(features[ids])
        t = y[ids]
        value = t[..., 1]
        exists, accept = t[..., 0]>=0, t[..., 0]==0
        if kind == 2:
            admission = F.binary_cross_entropy_with_logits(
                h[..., 0], accept.float(), reduction="none")
            # Normalize each overlap change by the tolerance band. Predict
            # the residual to the approximate raster measurement.
            delta = estimate[ids]+.075*h[..., 1:]
            reg = F.smooth_l1_loss(delta, t[..., 2:4]/.06,
                                   reduction="none", beta=.04).mean(-1)
            pred = h[..., 0].sigmoid()*(1.+delta.amin(-1)).clamp(0., 1.)
            terms = admission + 8.*reg*accept + (pred-value).square()
        elif kind == 3:
            label = (value[..., None] > levels).float()
            terms = F.binary_cross_entropy_with_logits(h, label, reduction="none").mean(-1)
            pred = h.sigmoid().mean(-1)
        elif kind == 1:
            terms = F.binary_cross_entropy_with_logits(h[..., 0], accept.float(), reduction="none")
            pred = h[..., 0].sigmoid()
        else:
            pred = h[..., 0] if kind == 4 else h[..., 0].sigmoid()
            terms = (pred-value).square()
        loss = (terms*exists).sum()/exists.sum().clamp(min=1)
        if weight:
            target = torch.softmax(torch.where(exists, value/.035, -100.), dim=1)
            rank = torch.log_softmax(torch.where(exists, pred/.06, -100.), dim=1)
            loss = loss-weight*(target*rank).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        sched.step()
    seconds = time.perf_counter()-tick
    linears = [layer for layer in model if isinstance(layer, nn.Linear)]
    params = dict(format=1, kind=kind, basis=basis, depth=len(linears), mu=mu, sd=sd)
    for i, layer in enumerate(linears):
        params[f"w{i}"] = layer.weight.detach().numpy()
        params[f"b{i}"] = layer.bias.detach().numpy()
    path = out/f"{trial}-{seed}.npz"
    np.savez(path, **params)
    ranker = Ranker(path)
    with torch.no_grad():
        h = model(features[ids])
        if kind == 2:
            delta = estimate[ids]+.075*h[..., 1:]
            pred = h[..., 0].sigmoid()*(1.+delta.amin(-1)).clamp(0., 1.)
        elif kind == 3:
            pred = h.sigmoid().mean(-1)
        elif kind == 4:
            pred = h[..., 0]
        else:
            pred = h[..., 0].sigmoid()
    errors = np.max(np.abs(pred.detach().numpy().reshape(-1) -
                            ranker(q.x[ids.numpy()].reshape(-1, q.x.shape[-1]))))
    if not errors < 1e-4:
        raise ValueError(f"NumPy forward check failed ({errors})")
    stats = board_metrics(dev, orders(dev, ranker))
    return dict(trial=trial, seed=seed, steps=steps,
                parameters=sum(p.numel() for p in model.parameters()),
                seconds=round(seconds, 3),
                value=round(float(np.mean([m["value"] for m in stats])), 8),
                accept=round(float(np.mean([m["accept"] for m in stats])), 8),
                forward_error=float(errors), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("work"))
    parser.add_argument("--trials", nargs="+", choices=TRIALS, default=["correct"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[271])
    parser.add_argument("--steps", type=int, default=2400)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    q = read(args.data/"train.npz")
    dev = read(args.data/"pilot.npz")
    if set(q.seed) & set(dev.seed):
        raise ValueError("Training and validation board IDs overlap")
    with (args.out/"results.tsv").open("a", encoding="utf-8", newline="") as log:
        for seed in args.seeds:
            for name in args.trials:
                result = train(q, dev, name, seed, args.out, args.steps)
                print(json.dumps(result), flush=True)
                tsv = csv.DictWriter(log, fieldnames=list(result), delimiter="\t")
                if log.tell() == 0:
                    tsv.writeheader()
                tsv.writerow(result)
                log.flush()


if __name__ == "__main__":
    main()
