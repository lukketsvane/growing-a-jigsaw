"""Learn from outcome differences across poses of the *same* opening.

Each optimisation step sees all three placements. A batch normaliser or
an input containing the series index could leak the order of alternatives.
The common network instead evaluates one placement at a time.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.intervene import BASE, VERSION
from scripts.synthetic import library
from seams.accord import Coupled


def instance(bank, row):
    jobs = [bank[int(i)] for i in row["types"]]
    n = len(jobs)
    pose = row["pose"]
    if pose.shape != (3, n, 4) or n != 9:
        raise ValueError("This trial uses three placements of a nine-piece board")
    data = Coupled(jobs, (0.0, 0.0, 3.0, 3.0), float(row["pitch"]))
    who = data.slot
    if not np.array_equal(who, row["owner"]):
        raise ValueError("The opening labels changed")
    if len(who) == 0:
        return None
    x = np.stack([data.features(p)[0] for p in pose], 1)
    y = np.stack(
        [row["success"], row["ink"][:, who] >= 0.90, row["iou"][:, who], row["width"][:, who]], -1
    ).transpose(1, 0, 2)
    weight = np.full((len(who), 4), 1.0 / len(who))
    weight[:, 1:] = 1.0 / (n * np.bincount(who)[who, None])
    return x, y, weight


def matrix(source, dest, count):
    bank = library("train")
    rows = []
    key = []
    token = None
    errors = 0
    for i in range(count):
        with np.load(source / f"{i:06d}.npz", allow_pickle=False) as z:
            r = {k: z[k] for k in z.files}
        if token is None:
            token = r["identity"]
        if (
            int(r["version"]) != VERSION
            or int(r["seed"]) != BASE + i
            or not np.array_equal(r["identity"], token)
        ):
            raise ValueError("Mixed data sources")
        errors += int(np.sum(r["error"] != ""))
        w = instance(bank, r)
        if w is not None:
            rows.append(w)
            key.extend([i] * len(w[0]))
        if (i + 1) % 256 == 0:
            print("assembled", i + 1, len(key), flush=True)
    x, y, weights = [np.concatenate(g).astype(np.float32) for g in zip(*rows)]
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.all(weights > 0)):
        raise ValueError("Missing or invalid matched observations")
    dest.parent.mkdir(exist_ok=True, parents=True)
    # All observations of one starting board stay on the same side of the split.
    with dest.open("wb") as file:
        np.savez(
            file,
            x=x,
            y=y,
            w=weights,
            key=np.asarray(key),
            identity=token,
            errors=errors,
            count=count,
        )
    print(
        "triplets",
        x.shape,
        "changes",
        int((np.ptp(y[:, :, 0], axis=1) > 0).sum()),
        "errors",
        errors,
        flush=True,
    )


# Number of geometric inputs, hidden layers, width, log-odds ranking and change losses.
CONFIG = {
    "mean": (41, 2, 64, 0.0, 0.0),
    "paired": (41, 2, 64, 0.55, 0.0),
    "accord": (69, 2, 64, 0.0, 0.0),
    "order": (69, 2, 64, 0.55, 0.0),
    "delta": (69, 2, 64, 0.0, 2.0),
    "both": (69, 2, 64, 0.55, 1.0),
    "rank": (69, 2, 64, 1.65, 0.0),
    "deep": (69, 3, 96, 0.55, 1.0),
    "linear": (69, 0, 1, 0.55, 1.0),
}


def contrast(scores, y):
    # All three unordered pairs. The sign of the logit difference matters
    # only when the two observed outcomes differ.
    i, j = (0, 0, 1), (1, 2, 2)
    tag = y[:, i] - y[:, j]
    gap = scores[:, i] - scores[:, j]
    return gap, tag


def loss_function(s, y, w, coeff, rank, change):
    import torch.nn.functional as F

    marginal = F.binary_cross_entropy_with_logits(s, y, reduction="none").mean(1)
    value = ((marginal * w).sum(0) / w.sum(0).clamp(min=1e-8)) @ coeff
    score = s[:, :, 0]
    target = y[:, :, 0]
    gap, sign = contrast(score, target)
    mass = w[:, :1]
    obs = mass * sign.abs()
    # Absolute predictions keep the additive level identifiable.
    value = value + rank * (obs * F.softplus(-sign * gap)).sum() / obs.sum().clamp(min=1e-8)
    delta, _ = contrast(score.sigmoid(), target)
    return value + change * ((delta - sign).square().mean(1) * mass[:, 0]).sum() / mass.sum().clamp(
        min=1e-8
    )


def metrics(scores, y, w):
    import torch.nn.functional as F

    a = scores[:, :, 0]
    target = y[:, :, 0]
    p = a.sigmoid()
    ww = w[:, :1]

    def average(z):
        return float((z.mean(1) * w[:, 0]).sum() / w[:, 0].sum())

    ce = F.binary_cross_entropy_with_logits(a, target, reduction="none")
    gap, sign = contrast(a, target)
    dp, _ = contrast(p, target)
    cc = sign.abs() * ww

    def conditional(z):
        return float((cc * z).sum() / cc.sum().clamp(min=1e-8))

    return dict(
        n=int(len(y)),
        changed=int(sign.abs().sum()),
        bce=average(ce),
        brier=average((p - target).square()),
        delta=average((dp - sign).square()),
        order=conditional((sign * gap > 0).float() + 0.5 * (gap == 0).float()),
        conditional=conditional(F.softplus(-sign * gap)),
    )


def train(file, out, trial, steps, seed, device, split=1792):
    import torch
    from torch import nn

    from scripts.network import save_checked
    from seams.potential import Potential

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    inputs, depth, width, rank, change = CONFIG[trial]

    def cast(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    with np.load(file, allow_pickle=False) as z:
        x = cast(z["x"][:, :, :inputs].copy())
        y, w = [cast(z[k]) for k in ["y", "w"]]
        group = z["key"]
        source = z["identity"].tolist()
        count = int(z["count"])
        errors = int(z["errors"])
    if not 0 < split < count:
        raise ValueError("Need independent training and calibration sheets")
    train_mask = torch.as_tensor(group < split, device=device)
    mean = x[train_mask].mean((0, 1))
    std = x[train_mask].std((0, 1)).clamp(min=0.02)
    features = ((x - mean) / std).clamp(-5.0, 5.0)
    xt, yt, wt = [v[train_mask] for v in (features, y, w)]
    xv, yv, wv = [v[~train_mask] for v in (features, y, w)]
    layers = []
    nf = inputs
    for _ in range(depth):
        layers.extend([nn.Linear(nf, width), nn.SiLU()])
        nf = width
    layers.append(nn.Linear(nf, 4))
    net = nn.Sequential(*layers).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.012)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=0.00018)
    coeff = cast([1.0, 0.28, 0.75, 0.08])
    log = []
    for step in range(1, steps + 1):
        ids = torch.randint(len(xt), (512,), device=device)
        pred = net(xt[ids])
        loss = loss_function(pred, yt[ids], wt[ids], coeff, rank, change)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        optimiser.step()
        rate.step()
        if step == 1 or step % 300 == 0 or step == steps:
            with torch.no_grad():
                scores = net(xv)
                if not torch.isfinite(scores).all():
                    raise ArithmeticError("Nonfinite logits")
                log.append(dict(step=step, **metrics(scores, yv, wv)))
    weights = dict(mean=mean.cpu().numpy(), std=std.cpu().numpy(), layers=depth + 1)
    for i, layer in enumerate(layers[::2]):
        weights[f"w{i}"] = layer.weight.detach().cpu().numpy()
        weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
    packed = io.BytesIO()
    np.savez(packed, **weights)
    dest = out / f"site-{trial}-{seed}"
    save_checked(dest.with_suffix(".npz"), packed.getvalue())
    reloaded = Potential(dest.with_suffix(".npz")).predict(x[~train_mask].cpu().numpy())
    diff = float(np.abs(reloaded - scores.sigmoid().cpu().numpy()).max())
    if not np.isfinite(diff) or diff > 3e-5:
        raise ValueError("Deployment predictions differ from training")
    info = dict(
        trial=trial,
        inputs=inputs,
        width=width,
        depth=depth,
        rank=rank,
        change=change,
        steps=steps,
        seed=seed,
        params=sum(m.numel() for m in net.parameters()),
        device=device,
        split=split,
        boards=count,
        n_train=len(xt),
        source=source,
        errors=errors,
        validation=log,
        diff=diff,
        sha256=hashlib.sha256(packed.getvalue()).hexdigest(),
    )
    save_checked(dest.with_suffix(".json"), json.dumps(info, indent=2).encode())
    print(dest.name, log[-1], diff, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("work/interventions"))
    parser.add_argument("--cache", type=Path, default=Path("work/matched.npz"))
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--split", type=int, default=1792)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--make", action="store_true")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1441])
    parser.add_argument("--trials", nargs="+", choices=CONFIG, default=list(CONFIG))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        if args.make:
            matrix(args.source, args.cache, args.count)
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            for seed in args.seeds:
                for trial in args.trials:
                    train(args.cache, args.out, trial, args.steps, seed, args.device, args.split)
        elif not args.make:
            parser.error("Choose --make, --out, or both")


if __name__ == "__main__":
    main()
