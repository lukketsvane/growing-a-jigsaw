"""Train both sides of the transfer with the same rooted reachability operator.

A piece can only earn credit on someone else's drawing if its root can
reach that drawing. Its own ink should also remain reachable. This
regularizer gives the hard route loss a gradient at the vulnerable parts
of the positive drawing, including parts far from every marked gap.
"""
import torch
import torch.nn.functional as F
from scripts.routes import connected, witness


def shift(x, owners, sites, transform):
    """Apply a D4 transform jointly to fields and terminal sites."""
    if x.size(-2) != x.size(-1):
        raise ValueError("Quarter turns require square batches")
    u = sites % x.size(-1)
    v = sites // x.size(-1)
    n = x.size(-1)
    if transform & 1:
        x = x.flip(-1)
        u = n-1-u
    if transform & 2:
        x = x.flip(-2)
        v = n-1-v
    if transform & 4:
        x = x.transpose(-2, -1)
        u, v = v, u
    return x, owners, v*n+u


def costs(scores, x, owners, sites, spec, with_maps=False):
    # The source and receiver share one graph and one budget.
    large = x[:, :, 9, :1, :1] > .625
    raw = connected(scores, x[:, :, 0], large, spec.steps, spec.operator)
    cert, ordered, forbidden, keep = witness(raw, owners, sites, spec.required)
    ok = torch.isfinite(cert) & keep
    valid = torch.nan_to_num(ordered, neginf=-4.)
    penalty = F.softplus((spec.target-valid)/.04)
    quantile = penalty[:, :, spec.required-1]
    core = penalty[:, :, :spec.required].mean(2)
    if spec.kind == "quota":
        count = torch.sigmoid((valid-spec.target)/.023).mean(2)
        core = F.softplus((.81-count)/.086)
    if spec.kind == "discount":
        short = .35*quantile + .65*core
        per = .2*short + 2.4*torch.tanh(short/3.)
    else:
        per = .35*quantile + .65*core
    donor = per.masked_fill(forbidden, 1.e4).amin(-1)
    serve = (donor*ok).sum()/ok.sum().clamp(min=1)

    ink = (x[:, :, 0] > 0) & torch.isfinite(raw)
    route = torch.where(ink, raw, 0.)
    # Soft fraction of input ink connected to this piece's own root.
    distance = F.softplus((.016-route)/.035)
    miss = torch.sigmoid((.016-route)/.028)
    def mean_over_ink(a):
        return (ink*a).sum((2, 3))/ink.sum((2, 3)).clamp_min(1)

    avg = mean_over_ink(distance)
    fail = mean_over_ink(miss)
    # A saturated penalty on very remote pixels. A quadratic penalty
    # prioritizes drawings that lose a large share of their ink.
    if spec.kind == "recall":
        retain = .22*avg+8.*F.relu(fail-.08).square()
    elif spec.kind == "ink":
        retain = avg
    elif spec.kind == "warm":
        retain = .2*avg+mean_over_ink(distance.clamp(max=3.))
    else:
        retain = .24*avg+4.*fail.square()
    return (serve, retain.mean(), raw) if with_maps else (serve, retain.mean())
