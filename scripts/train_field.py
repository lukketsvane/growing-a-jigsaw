"""Train an exchangeable ownership network, using only unlabelled packs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from scripts.network import ScoreNet, export, objectives, stroke_logits, TAU

# fit loss, positive ownership, stroke likelihood, squared reach, opening, TV
TRIALS = {
    "fit":      ("apart", 12, False, [2., .20, 0., 3., 1., .16]),
    "apart":    ("apart", 12, False, [2., .20, .30, 3., 1., .16]),
    "hard":     ("nearest", 12, False, [2., .20, .30, 3., 1., .16]),
    "joint":    ("joint", 12, False, [2., .20, .30, 3., 1., .16]),
    "blind":    ("joint", 12, True,  [2., .20, .30, 3., 1., .16]),
    "free":     ("joint", 12, False, [2., .20, .30, 3., 0., .16]),
    "faint":    ("joint", 12, False, [2., .20, .10, 3., 1., .16]),
    "strong":   ("joint", 12, False, [2., .20, .80, 3., 1., .16]),
    "narrow":   ("joint", 8, False,  [2., .20, .30, 3., 1., .16]),
    "wide":     ("joint", 24, False, [2., .20, .30, 3., 1., .16]),
}


class Packs:
    def __init__(self, path, device, prior=False):
        self.x = torch.from_numpy(np.load(path/"views.npy")).to(device)
        if prior:
            extra = torch.from_numpy(np.load(path/("corridor.npy" if prior == 2 else "prior.npy"))).to(device)
            self.x = torch.cat([self.x, extra], 2)
        with np.load(path/"labels.npz", allow_pickle=False) as z:
            self.owners = torch.tensor(z["owners"], dtype=torch.long, device=device)
            self.sites = torch.tensor(z["sites"], dtype=torch.long, device=device)
        self.n = len(self.x)

    def batch(self, inds):
        return self.x[inds].float()/127., self.owners[inds], self.sites[inds]


def predict(net, x, amp=False):
    if net is None:
        return x[:, :, 0]*.75
    if getattr(net, "collective", False):
        return net.board(x, amp)
    b, n, c, h, w = x.shape
    xy = x.flatten(0, 1).contiguous(memory_format=torch.channels_last)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
        raw = net(xy)
    return raw.float().reshape(b, n, h, w)


@torch.no_grad()
def measure(dev, net, batch_size):
    counts = []
    terms = []
    for i in range(0, dev.n, batch_size):
        x, owner, sites = dev.batch(slice(i, i+batch_size))
        scores = predict(net, x)
        terms.append(objectives(scores, x, owner, sites))
        votes, avoid, keep = stroke_logits(scores, owner, sites)
        pick = votes.argmax(-1)
        parts = torch.arange(scores.size(1), device=x.device)
        shares = (pick[..., None] == parts).float().mean(2)
        donor = shares.masked_fill(avoid, 0.).amax(-1)
        free = 1.-(shares*avoid).sum(-1)
        counts.append(torch.stack([keep.sum(), ((free >= .75) & keep).sum(),
                                   ((donor >= .75) & keep).sum(), (donor*keep).sum()]))
    n, opened, single, fraction = torch.stack(counts).sum(0).tolist()
    losses = torch.stack(terms).mean(0).tolist()
    return dict(raw_open=round(opened/n, 5), raw_single=round(single/n, 5),
                mean_fraction=round(fraction/n, 5),
                losses=[round(x, 6) for x in losses])


def train(args, train_set, dev, trial, seed):
    method, width, blind, weights = TRIALS[trial]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = train_set.x.device
    net = ScoreNet(width, blind).to(device=device, memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in net.parameters())
    coeff = torch.tensor(weights, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00012)
    start = time.perf_counter()
    run = args.out/f"{trial}-{seed}"
    amp = (device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32)
    rows = []
    for step in range(1, args.steps+1):
        ids = rng.integers(train_set.n, size=args.batch)
        x, owner, sites = train_set.batch(ids)
        scores = predict(net, x, amp=amp)
        vector = objectives(scores, x, owner, sites, method)
        loss = vector @ coeff
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if step in (1, args.steps) or step % args.report == 0:
            metrics = measure(dev, net, args.batch)
            if not np.isfinite(metrics["losses"]).all():
                raise RuntimeError(f"Nonfinite result at update {step}")
            entry = dict(trial=trial, seed=seed, step=step, params=parameters,
                         bf16=amp, seconds=round(time.perf_counter()-start, 3),
                         **metrics)
            rows.append(entry)
            print(json.dumps(entry), flush=True)
            if args.keep_steps and step != args.steps and step > 1:
                export(net, run.parent/f"{run.name}-{step}.npz")
    export(net, run.with_suffix(".npz"))
    rows[-1]["sha256"] = hashlib.sha256(run.with_suffix(".npz").read_bytes()).hexdigest()
    run.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/tensors"))
    parser.add_argument("--out", type=Path, default=Path("work/field"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trials", choices=TRIALS, nargs="+", default=["joint"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1441])
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--report", type=int, default=250)
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--keep-steps", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    train_set = Packs(args.root/f"train-{args.side}", args.device)
    dev = Packs(args.root/f"valid-{args.side}", args.device)
    print("Distance baseline", measure(dev, None, args.batch), flush=True)
    for seed in args.seeds:
        for trial in args.trials:
            train(args, train_set, dev, trial, seed)


if __name__ == "__main__":
    main()
