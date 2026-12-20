"""Train the network to keep a protected route from one donor to a negative stroke."""
from dataclasses import dataclass, asdict, replace
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from scripts.network import ScoreNet, export, objectives, save_checked
from scripts.routes import route_objective
from scripts.train_field import Packs, predict, measure


@dataclass(frozen=True)
class Setting:
    width: int = 12
    retention: float = 0.
    rounds: int = 0
    mode: int = 1
    horizon: int = 20
    retain: float = .40
    through: bool = False
    two_sided: bool = False
    fraction: float = .90
    ink_margin: float = .012
    temperature: float = .016
    couple: float = .40
    hinge: float = .30
    cap: float = 4.
    cool: bool = False
    flip: bool = False
    contact: str = "off"
    block: float = 0.
    cut: float = 1.65
    ratio: float = .50
    smooth: int = 3
    bearings: int = 4
    softness: float = .021
    blind: bool = False
    prior: int = 0
    operator: str = "path"
    kind: str = "soft"
    weight: float = .22
    target: float = .045
    required: int = 12
    steps: int = 20
    # Positive IoU, positive fragments, marginal likelihood, distance, thinness, TV
    weights: tuple = (2., .20, .09, 3., 1., .16)


BASE = Setting()
VARIANTS = {
    "route": BASE,
    "point": replace(BASE, operator="point"),
    "local": replace(BASE, operator="local"),
    "all": replace(BASE, required=15),
    "loose": replace(BASE, required=9),
    "quantile": replace(BASE, kind="exact"),
    "average": replace(BASE, kind="mean"),
    "light": replace(BASE, weight=.09),
    "firm": replace(BASE, weight=.52),
    "wide": replace(BASE, width=24),
    "small": replace(BASE, width=8),
    "blind": replace(BASE, blind=True),
    "narrow": replace(BASE, target=.015),
    "margin": replace(BASE, target=.085),
    "route-only": replace(BASE, weights=(2., .20, 0., 3., 1., .16)),
    "joint-control": replace(BASE, weight=0.),
    "rim": replace(BASE, prior=True, weight=.57, operator="strict"),
    "guard": replace(BASE, prior=True, weight=.48, operator="thick"),
    "cap": replace(BASE, prior=True, weight=.75, kind="bounded"),
    "hold": replace(BASE, prior=True, weight=.99, required=14),
    "share": replace(BASE, prior=True, weight=.43, kind="share", target=.017),
    "rim-share": replace(BASE, prior=True, weight=.43, operator="strict", kind="share", target=.017),
    "guard-share": replace(BASE, prior=True, weight=.43, operator="thick", kind="share", target=.017),
    "guard-cap": replace(BASE, prior=True, weight=.57, operator="thick", kind="bounded"),
    "inset": replace(BASE, prior=True, weight=.60, operator="inset"),
    "inset-cap": replace(BASE, prior=True, weight=.84, operator="inset", kind="bounded"),
    "deep": replace(BASE, prior=True, weight=.8, steps=32, target=.024, kind="bounded"),
    "clean": replace(BASE, prior=True, weight=.73, steps=28, target=.018,
                     kind="share", weights=(3., .30, .11, 1., 1., .08)),
    "quarter": replace(BASE, prior=True, weight=.70, steps=28, target=.028, required=14,
                       width=16, weights=(2., .20, .06, 1., 1.8, .07)),
    "wide-guard": replace(BASE, prior=True, weight=.44,
                          operator="thick", width=16, weights=(3., .30, .12, 1., 1.8, .08)),
    "bid": replace(BASE, prior=True),
    "bid-fit": replace(BASE, prior=True, weight=0., weights=(2., .20, 0., 3., 1., .16)),
    "bid-free": replace(BASE, prior=True, weight=0., weights=(2., .20, .30, 3., 1., .16)),
    "bid-local": replace(BASE, prior=True, operator="local"),
    "bid-point": replace(BASE, prior=True, operator="point"),
    "bid-strong": replace(BASE, prior=True, weight=.48),
    "bid-light": replace(BASE, prior=True, weight=.10),
    "bid-wide": replace(BASE, prior=True, width=24),
    "bid-all": replace(BASE, prior=True, required=15),
    "bid-pure": replace(BASE, prior=True, weights=(2., .20, 0., 3., 1., .16)),
    "bid-balance": replace(BASE, prior=True, weights=(3., .29, .20, 1., .3, .075), weight=.46),
    "bid-full": replace(BASE, prior=True, weights=(3., .29, .20, 1., .3, .075), weight=.75,
                        width=16, required=15),
}


# The alternative proposal has two channels too. It routes through the
# free surface by a shortest path instead of jumping to a nearby outline.
for key, parent in {
    "path-prior": "bid", "path-fit": "bid-fit", "path-balance": "bid-balance",
    "path-firm": "bid-strong", "path-hold": "hold", "path-share": "share",
    "path-inset": "inset", "path-local": "bid-local", "path-free": "bid-free",
    "path-cover": "quarter", "path-deep": "deep", "path-border": "clean"
}.items():
    VARIANTS[key] = replace(VARIANTS[parent], prior=2)


# Paired ablations of the positive and negative uses of the same graph.
PAIR = replace(BASE, prior=1, weight=.83, target=.024, steps=28, required=13,
               kind="discount", retention=.42)
PAIRS = {
    "pair-control": replace(PAIR, retention=0.),
    "pair": PAIR,
    "pair-soft": replace(PAIR, retention=.18),
    "pair-firm": replace(PAIR, retention=.80),
    "pair-ink": replace(PAIR, retention=.22, kind="ink"),
    "pair-quota": replace(PAIR, retention=.33, weight=.60, kind="quota"),
    "pair-high": replace(PAIR, retention=.74, weight=1.35),
    "pair-thin": replace(PAIR, retention=.56, weight=1.25, steps=20, required=12),
    "pair-recall": replace(PAIR, retention=.45, kind="recall", weight=1.1),
    "pair-tie": replace(PAIR, retention=.26, weight=1.22, required=14),
    "pair-solo": replace(PAIR, weight=.73, flip=True),
    "pair-opt": replace(PAIR, weight=1.12, flip=True, width=16, kind="recall"),
    "pair-warm": replace(PAIR, retention=.34, weight=.97, kind="warm"),
}
VARIANTS.update(PAIRS)
VARIANTS.update({"geo-"+k: replace(v, prior=2) for k, v in PAIRS.items()})


# A second graph on the pieces themselves. Other than this added loss all
# of these paired comparisons share the same prior and rooted objective.
LOCK = replace(PAIR, retention=.20, contact="group", block=.66)
LOCKS = {
    "lock-control": replace(LOCK, block=0.),
    "lock": LOCK,
    "lock-light": replace(LOCK, block=.28),
    "lock-strong": replace(LOCK, block=1.38),
    "lock-local": replace(LOCK, contact="local"),
    "lock-root": replace(LOCK, contact="support"),
    "lock-root-strong": replace(LOCK, contact="support", block=1.35),
    "lock-wide": replace(LOCK, smooth=5, block=1.6),
    "lock-hold": replace(LOCK, cut=2.8, block=1.9),
    "lock-dense": replace(LOCK, bearings=7, ratio=.57, block=1.3, cut=1.80),
    "lock-fine": replace(LOCK, softness=.012, block=1.1, smooth=5),
    "lock-firm": replace(LOCK, weight=1.45, block=1.24, ratio=.62, cut=1.16),
}
VARIANTS.update(LOCKS)


# Control both the source drawing and a recipient via a paired quota.
BOTH = replace(BASE, prior=2, two_sided=True, weight=.57, retention=.30, steps=32,
               target=.016, required=12, weights=(2., .20, .09, 2., .8, .10))
DUAL = {
    "both": BOTH,
    "both-weak": replace(BOTH, retention=.12),
    "both-firm": replace(BOTH, retention=.72),
    "both-coupled": replace(BOTH, retention=.12, couple=.88),
    "both-cold": replace(BOTH, temperature=.009, cool=True),
    "both-warm": replace(BOTH, temperature=.025),
    "both-stiff": replace(BOTH, weight=.9, required=13, retention=.50),
    "both-strict": replace(BOTH, fraction=.95, ink_margin=.022),
    "both-easy": replace(BOTH, fraction=.84, ink_margin=.0),
    "both-tough": replace(BOTH, required=14, target=.03, hinge=.55),
    "both-plain": replace(BOTH, couple=0., retention=0.),
    "both-cost": replace(BOTH, couple=.6, cap=2.2, hinge=.60, flip=True),
    "both-flip": replace(BOTH, flip=True, required=13, width=16),
    "both-lock": replace(BOTH, block=.58, contact="group"),
    "both-lock-firm": replace(BOTH, block=1.5, contact="group", smooth=5),
}
VARIANTS.update(DUAL)
VARIANTS.update({"plain-"+k: replace(v, prior=1) for k, v in DUAL.items()})


# Feed a shared representation of rooted access back into the scorer.
RETURN = replace(VARIANTS["path-balance"], rounds=2, mode=1)
EXCHANGE = {
    "return": RETURN,
    "return-prior": replace(RETURN, rounds=1),
    "return-self": replace(RETURN, mode=0),
    "return-local": replace(RETURN, mode=2),
    "return-margin": replace(RETURN, mode=3),
    "return-grad": replace(RETURN, through=True),
    "return-multi": replace(RETURN, rounds=3, retain=.57),
    "return-lock": replace(RETURN, retention=.2, weight=.80, kind="discount",
                           contact="group", block=.74),
    "return-both": replace(BOTH, rounds=2),
    "return-both-grad": replace(BOTH, rounds=2, through=True),
    "return-wide": replace(RETURN, width=16, weight=.67, required=13),
    "return-short": replace(RETURN, horizon=12),
    "return-tall": replace(RETURN, horizon=32),
    "return-thin": replace(VARIANTS["geo-pair-thin"], rounds=2),
}
VARIANTS.update(EXCHANGE)
VARIANTS.update({"line-"+k: replace(v, prior=1) for k, v in EXCHANGE.items()})
VARIANTS.update({"bare-"+k: replace(v, prior=0) for k, v in EXCHANGE.items()})


def objective(scores, x, owner, sites, spec, coeff, orientation=0., progress=1.):
    """Same criterion for amortized training and single-instance optimization."""
    vector = objectives(scores, x, owner, sites, "joint")
    loss = vector @ coeff
    if spec.two_sided or spec.retention or spec.kind == "discount":
        if spec.two_sided:
            from scripts.two_sided import deficits
            negative, positive, maps = deficits(scores, x, owner, sites, spec, progress)
        else:
            from scripts.reciprocal import costs
            negative, positive, maps = costs(scores, x, owner, sites, spec, with_maps=True)
        if spec.block:
            from scripts.blocking import movement
            loss = loss + spec.block*movement(scores, maps, spec, orientation)
        loss = loss + spec.weight*negative + spec.retention*positive
    elif spec.weight:
        route = route_objective(scores, x, owner, sites, operator=spec.operator,
                                steps=spec.steps, required=spec.required,
                                kind=spec.kind, target=spec.target)[0]
        loss = loss + spec.weight*route
    return loss


def train(args, train_set, dev, trial, seed):
    spec = VARIANTS[trial]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    augment = np.random.default_rng(seed+6612)
    direction = np.random.default_rng(seed+7719)
    device = train_set.x.device
    if spec.rounds:
        from scripts.exchange import Exchange
        net = Exchange(spec.width, spec.prior, spec.rounds, spec.mode, spec.horizon,
                       spec.retain, spec.through)
    else:
        net = ScoreNet(spec.width, spec.blind, spec.prior)
    net = net.to(device=device, memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in net.parameters())
    coeff = torch.tensor(spec.weights, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00012)
    start = time.perf_counter()
    run = args.out/f"{trial}-{seed}"
    amp = (device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32)
    # Only the forward, backward and clipping operations are captured. AdamW
    # and its scheduler run as usual, including one update per warmup batch.
    use_graph = getattr(args, "graph", False)
    graph = None
    def backward(x, owner, sites, orientation, progress):
        scores = predict(net, x, amp=amp)
        loss = objective(scores, x, owner, sites, spec, coeff, orientation, progress)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)

    rows = []
    for step in range(1, args.steps+1):
        ids = rng.integers(train_set.n, size=args.batch)
        x, owner, sites = train_set.batch(ids)
        if spec.flip:
            from scripts.reciprocal import shift
            x, owner, sites = shift(x, owner, sites, int(augment.integers(8)))
        offset = direction.random() if spec.block else 0.
        if not use_graph or step <= 5:
            backward(x, owner, sites, offset, step/args.steps)
        else:
            if graph is None:
                # Keep the buffers, weights and gradient allocations alive for
                # all replays. A re-capture for every new shape is avoided by
                # using full batches and one static spatial shape.
                X, O, S = (t.contiguous() for t in (x, owner, sites))
                angle = torch.tensor(offset, device=device)
                clock = torch.tensor(step/args.steps, device=device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
                    backward(X, O, S, angle, clock)
            else:
                X.copy_(x)
                O.copy_(owner)
                S.copy_(sites)
                angle.fill_(offset)
                clock.fill_(step/args.steps)
            graph.replay()
        opt.step()
        sched.step()
        if step in (1, args.steps) or step % args.report == 0:
            metrics = measure(dev, net, args.batch)
            with torch.no_grad():
                counts = []
                for i in range(0, dev.n, args.batch):
                    a, b, c = dev.batch(slice(i, i+args.batch))
                    counts.append(torch.stack(route_objective(predict(net, a), a, b, c)[1:]))
                eligible, total, accessible = torch.stack(counts).sum(0).tolist()
            if not np.isfinite(metrics["losses"]).all():
                raise RuntimeError(f"Nonfinite result at update {step}")
            entry = dict(trial=trial, seed=seed, step=step, params=parameters,
                         bf16=amp, graph=use_graph, seconds=round(time.perf_counter()-start, 3),
                         certified=round(eligible/total, 5), accessible=accessible, **metrics)
            rows.append(entry)
            print(json.dumps(entry), flush=True)
            if args.keep_steps and step != args.steps and step > 1:
                export(net, run.parent/f"{run.name}-{step}.npz")
    export(net, run.with_suffix(".npz"))
    rows[-1]["sha256"] = hashlib.sha256(run.with_suffix(".npz").read_bytes()).hexdigest()
    rows[-1]["setting"] = asdict(spec)
    save_checked(run.with_suffix(".json"), json.dumps(rows, indent=2).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/tensors"))
    parser.add_argument("--out", type=Path, default=Path("work/routes"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trials", choices=VARIANTS, nargs="+", default=["route"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1441])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--report", type=int, default=300)
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--keep-steps", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--graph", action="store_true", help="Replay fixed-shape CUDA training passes")
    args = parser.parse_args()
    if args.graph and not args.device.startswith("cuda"):
        parser.error("--graph requires a CUDA device")
    if min(args.steps, args.report, args.batch) < 1:
        parser.error("--steps, --report and --batch must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    if len({VARIANTS[t].prior for t in args.trials}) != 1:
        parser.error("Use separate runs for models with and without bridge inputs")
    prior = VARIANTS[args.trials[0]].prior
    train_set = Packs(args.root/f"train-{args.side}", args.device, prior)
    dev = Packs(args.root/f"valid-{args.side}", args.device, prior)
    for seed in args.seeds:
        for trial in args.trials:
            if not args.graph:
                train(args, train_set, dev, trial, seed)
                continue
            # Warmup must happen on a non-default stream, too.
            stream = torch.cuda.Stream(device=args.device)
            default = torch.cuda.current_stream(args.device)
            stream.wait_stream(default)
            with torch.cuda.stream(stream):
                train(args, train_set, dev, trial, seed)
            default.wait_stream(stream)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
