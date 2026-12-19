"""A latent donor must serve the stroke through its own connected material.

All certificates here apply to the scored grid before vectorization. They
exclude the owner of the input recess. No frozen labels are required.
"""
import torch
import torch.nn.functional as F
from scripts.network import stroke_logits


def margins(scores):
    """Signed score difference from the strongest competing piece."""
    if scores.size(1) < 2:
        raise ValueError("A transfer needs two or more pieces")
    first, who = scores.max(1, keepdim=True)
    mask = torch.arange(scores.size(1), device=scores.device)[None, :, None, None] == who
    second = torch.where(mask, -torch.inf, scores).amax(1, keepdim=True)
    return scores-torch.where(mask, second, first)


def lifted(m, large):
    """Capacity of each footprint. A node is a two-by-two tile of centres."""
    a = -F.max_pool2d(-m, kernel_size=4, padding=1, stride=2)
    b = -F.max_pool2d(-m, kernel_size=6, padding=2, stride=2)
    return torch.where(large, b, a)


def lower(v, large):
    """Best capacity reaching a footprint that covers each query point."""
    dense = F.interpolate(v, scale_factor=2)
    return torch.where(large, F.max_pool2d(dense, 5, 1, 2), F.max_pool2d(dense, 3, 1, 1))


def propagate(capacity, roots, steps):
    """Widest paths of up to steps king moves, including a zero-length path."""
    value = torch.where(roots, capacity, -torch.inf)
    for _ in range(steps):
        value = torch.minimum(capacity, F.max_pool2d(value, 3, 1, 1))
    return value


def connected(scores, source, large, steps=20, operator="path"):
    m = margins(scores)
    if operator == "point":
        return m
    cap = lifted(m, large)
    if operator == "local":
        return lower(cap, large)
    inside = F.avg_pool2d(source, 2)
    origin = inside.flatten(2).argmax(-1, keepdim=True)
    roots = torch.zeros_like(inside, dtype=torch.bool).flatten(2)
    roots.scatter_(2, origin, True)
    v = propagate(cap, roots.reshape_as(inside), steps)
    return lower(v, large)


def witness(maps, owners, sites, required=12):
    """Exact k-of-K certificate for one fixed but unnamed recipient."""
    x, forbidden, keep = stroke_logits(maps, owners, sites)
    ordered = x.sort(dim=2, descending=True).values
    values = ordered[:, :, required-1, :].masked_fill(forbidden, -torch.inf)
    return values.amax(-1), ordered, forbidden, keep


def route_objective(scores, x, owners, sites, operator="path", steps=20,
                    required=12, kind="soft", target=.045):
    # The last channel stores 1.625 mm as a fraction of one tenth of a pitch.
    large = x[:, :, 9, :1, :1] > .625
    maps = connected(scores, x[:, :, 0], large, steps, operator)
    cert, ordered, forbidden, keep = witness(maps, owners, sites, required)
    accessible = torch.isfinite(cert) & keep
    # Finite cap avoids infinities on inaccessible donors and padded entries.
    ordered = torch.nan_to_num(ordered, neginf=-4.)
    penalty = F.softplus((target-ordered)/.04)
    quantile = penalty[:, :, required-1]
    if kind == "exact":
        by_piece = quantile
    elif kind == "mean":
        by_piece = penalty.mean(2)
    else:
        by_piece = .35*quantile+.65*penalty[:, :, :required].mean(2)
    best = by_piece.masked_fill(forbidden, 1.e4).amin(-1)
    loss = (best*accessible).sum()/accessible.sum().clamp(min=1)
    eligible = (cert > 0) & keep
    return loss, eligible.sum(), keep.sum(), accessible.sum()
