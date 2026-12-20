"""Fit and independently score an action-value estimate for initial placement."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.synthetic import library
from seams.siting import neighbourhood, proposal


def batches(bank, path):
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    sites = a["sites"]
    count = len(sites)
    side = int(a["side"])
    bounds = (0.0, 0.0, side, side)
    near = neighbourhood(sites)
    xx, yy, weight = [], [], []
    for k, j in enumerate(a["types"]):
        shape = bank[j]
        features, _ = proposal(
            shape, bounds, sites, near, np.array([k]), a["angles"][k : k + 1], a["span"] / side
        )
        x = features[0, 0]
        m = len(x)
        target = np.zeros((m, 4))
        ok = a["owner"] == k
        assert ok.sum() == len(shape.slots)
        if ok.any():
            target[:, 0] = a["success"][ok]
        target[:, 1] = float(a["ink"][k] >= 0.9)
        target[:, 2] = a["iou"][k]
        target[:, 3] = a["sound"][k]
        w = np.ones_like(target) / (count * m)
        w[:, 0] = float(ok.any()) / max(1, len(a["owner"]))
        xx.append(x)
        yy.append(target)
        weight.append(w)
    return np.concatenate(xx), np.concatenate(yy), np.concatenate(weight)


def matrix(source, count, file):
    bank = library("train")
    key = []
    groups = []
    for i in range(count):
        v = batches(bank, source / f"{i:06d}.npz")
        key.extend([i] * len(v[0]))
        groups.append(v)
        if i % 256 == 255:
            print(i + 1, count, flush=True)
    x, y, w = [np.concatenate(g).astype(np.float32) for g in zip(*groups)]
    with file.open("wb") as out:
        np.savez(out, x=x, y=y, w=w, key=np.array(key))
    print("assembled", x.shape, "layouts", len(groups), flush=True)


def fit(file, out, width, depth, steps, seed, device, split=1792):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from scripts.network import save_checked

    def read(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    with np.load(file, allow_pickle=False) as z:
        x, y, w, k = [read(z[a]) for a in ("x", "y", "w", "key")]
    train = k < split
    if train.all() or (~train).all():
        raise ValueError("Provide both training and validation layouts")
    mean = x[train].mean(0)
    std = x[train].std(0).clamp(min=0.02)
    xt = ((x - mean) / std).clamp(-5.0, 5.0)
    xx, yy, ww = xt[train], y[train], w[train]
    vx, vy, vw = xt[~train], y[~train], w[~train]
    layers = []
    nf = x.size(1)
    for _ in range(depth):
        layers.extend([nn.Linear(nf, width), nn.SiLU()])
        nf = width
    layers.append(nn.Linear(nf, 4))
    net = nn.Sequential(*layers).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)
    coeff = read([1.0, 0.28, 0.75, 0.08])
    scores = []
    for step in range(1, steps + 1):
        ids = torch.randint(len(xx), (1024,), device=device)
        pred = net(xx[ids])
        err = F.binary_cross_entropy_with_logits(pred, yy[ids], reduction="none")
        loss = ((ww[ids] * err).sum(0) / ww[ids].sum(0).clamp_min(0.01)) @ coeff
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in (1, steps) or step % 200 == 0:
            with torch.no_grad():
                logits = net(vx)
                p = logits.sigmoid()
                bce = F.binary_cross_entropy_with_logits(logits, vy, reduction="none")
                rmse = (((p - vy).square() * vw).sum(0) / vw.sum(0)).sqrt()
                metrics = (vw * bce).sum(0) / vw.sum(0)
                scores.append(dict(step=step, bce=metrics.tolist(), rmse=rmse.tolist()))
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Non-finite model")
    values = {"mean": mean.cpu().numpy(), "std": std.cpu().numpy(), "layers": depth + 1}
    for i, layer in enumerate(m for m in layers if isinstance(m, nn.Linear)):
        values[f"w{i}"] = layer.weight.detach().cpu().numpy()
        values[f"b{i}"] = layer.bias.detach().cpu().numpy()
    data = io.BytesIO()
    np.savez(data, **values)
    run = out / f"site-{depth}x{width}-{seed}"
    save_checked(run.with_suffix(".npz"), data.getvalue())
    from seams.siting import Value

    net2 = Value(run.with_suffix(".npz"))
    diff = np.abs(net2.predict(x[~train].cpu().numpy()) - p.cpu().numpy()).max()
    if diff > 3.0e-5:
        raise ValueError(f"Reload mismatch {diff}")
    metadata = dict(
        width=width,
        depth=depth,
        steps=steps,
        seed=seed,
        params=sum(m.numel() for m in net.parameters()),
        split=split,
        device=device,
        validation=scores,
        diff=float(diff),
    )
    save_checked(run.with_suffix(".json"), json.dumps(metadata, indent=2).encode())
    print(run.name, scores[-1], float(diff), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("work/value"))
    p.add_argument("--cache", type=Path, default=Path("work/placement.npz"))
    p.add_argument("--out", type=Path, default=Path("work/weights"))
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--split", type=int, default=1792)
    p.add_argument("--make", action="store_true")
    p.add_argument("--only-data", action="store_true")
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--seeds", type=int, nargs="+", default=[1441])
    p.add_argument("--device", default="cuda")
    p.add_argument("--nets", nargs="+", default=["0x1", "1x32", "2x64", "3x96"])
    args = p.parse_args()
    if args.make:
        matrix(args.source, args.count, args.cache)
    if args.only_data:
        return
    args.out.mkdir(exist_ok=True, parents=True)
    for s in args.seeds:
        for cfg in args.nets:
            d, w = map(int, cfg.split("x"))
            fit(args.cache, args.out, w, d, args.steps, s, args.device, args.split)


if __name__ == "__main__":
    main()
