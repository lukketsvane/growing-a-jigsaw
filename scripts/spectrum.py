"""One sort per recess integrates two area thresholds and a score budget.

At a gap quota above one half, only one donor can possibly matter at
nonnegative margins. Its identity is inferred once at zero. This removes
the candidate count from the sort. It does not impose a target label on
the network. A separate penalty on negative margins gives gradients on
gaps that are still unreachable. That penalty is not a certificate.
"""

import math

import torch
import torch.nn.functional as F

from scripts.area import Integrals
from scripts.survival import scores_to_reach


class Sparse(Integrals):
    """Keep only the nonzero area elements in each source silhouette."""

    def __init__(self, path, device):
        super().__init__(path, device)
        with torch.no_grad():
            a = self.ink.flatten(2).float()
            size = max(1, int((a > 0).sum(2).amax().item()))
            self.indices = a.topk(size, dim=2).indices
            area = a.gather(2, self.indices)
            self.sizes = area / area.sum(2, keepdim=True).clamp_min(1.0)
            del self.ink

    def batch(self, indices):
        return (
            self.indices[indices],
            self.sizes[indices],
            self.owner[indices],
            self.where[indices].long(),
            self.mass[indices],
        )


@torch.no_grad()
def recipient(field, owner, where, mass, fallback=0.035):
    """Pick the unique possible majority, breaking other ties by near wins.

    The input is [batch, pieces, pixels]. Strictly positive sets must be
    disjoint. No tie at zero can qualify. If nobody has a majority the
    exact positive utility is already zero for this gap. In that case the
    fallback chooses which potential bridge to improve.
    """
    if field.size(1) < 2:
        raise ValueError("A gap requires a second piece")
    # Top two suffice. The excluded source can occupy at most one place.
    best, labels = field.topk(2, dim=1)
    ids = where.flatten(1).unsqueeze(1).expand(-1, 2, -1)
    idx = labels.gather(2, ids).reshape(-1, 2, *where.shape[1:])
    val = best.gather(2, ids).reshape_as(idx)
    exclude = idx[:, 0] == owner[..., None]
    label = torch.where(exclude, idx[:, 1], idx[:, 0])
    score = torch.where(exclude, val[:, 1], val[:, 0])
    b, g = owner.shape
    support = mass.new_zeros((b, g, field.size(1)))
    support.scatter_add_(2, label, mass * (score > 0))
    if fallback:
        close = torch.zeros_like(support)
        close.scatter_add_(2, label, mass * torch.exp(score.clamp_max(0) / fallback))
        support = torch.where(support.amax(-1, keepdim=True) > 0.5, support, close)
    support.scatter_(2, owner.clamp_min(0).unsqueeze(-1), -1.0)
    return support.argmax(-1)


def rising(cumulative, centre, span):
    """CDF at the measured mass of a uniform or a point quota."""
    if span == 0.0:
        return (cumulative >= centre).to(cumulative.dtype)
    return ((cumulative - (centre - span)) / (2 * span)).clamp(0, 1)


def jumps(events):
    return torch.diff(events, dim=-1, prepend=torch.zeros_like(events[..., :1]))


def paired_sweep(s, a, d, w, p=0.9, q=0.75, dp=0.07, dq=0.18, independent=True, auxiliary=0.0):
    """Survival thresholds and their probability masses.

    s and d are supported margins for source and donor. a and w are their
    area atoms. The last dimension indexes sites. Margins may equal -inf.
    The missing mass of the returned measure lies at -inf. Sorting ties
    in any order assigns the same total probability to the tied value.
    """
    if not (0 <= dp < p and p + dp <= 1 and 0 <= dq < q and q + dq <= 1):
        raise ValueError("Quota interval outside (0,1]")
    if not 0 <= auxiliary <= 1:
        raise ValueError("Marginal weight outside [0,1]")
    z, order = torch.cat((s, d), -1).sort(descending=True, dim=-1)
    with torch.no_grad():
        i = torch.cat((a, torch.zeros_like(w)), -1).gather(-1, order).cumsum(-1)
        j = torch.cat((torch.zeros_like(a), w), -1).gather(-1, order).cumsum(-1)
        u = rising(i, p, dp)
        v = rising(j, q, dq)
        meet = u * v if independent else torch.minimum(u, v)
        if auxiliary:
            meet = (1 - auxiliary) * meet + auxiliary * v
    return z, jumps(meet)


def atoms(field, ink_index, ink_mass, owner, where, mass):
    """Pack the exact majority test into two lists of area elements."""
    a = field.flatten(2)
    if a.ndim != 3:
        raise ValueError("Expect one field per piece")
    donor = recipient(a, owner, where, mass)
    i = owner.clamp_min(0)
    b = torch.arange(len(a), device=a.device)[:, None, None]
    d = a[b, donor[..., None], where]
    src = a.gather(-1, ink_index)
    k = i.unsqueeze(-1).expand(-1, -1, src.size(2))
    return src, (src.gather(1, k), ink_mass.gather(1, k), d, mass)


def probability(z, delta, scale):
    """Exact success for exponential 2*epsilon with mean scale."""
    if isinstance(scale, (int, float)) and scale <= 0:
        raise ValueError("Positive budget scale required")
    return (-torch.expm1(-z.clamp_min(0.0) / scale) * delta).sum(-1)


def expectation(z, delta, scale, hinge, temperature):
    """Pure survival loss plus a separately weighted continuation below zero."""
    positive = 1 - probability(z, delta, scale)
    if not hinge:
        return 4.0 * positive
    # The unobservable mass (outside the sheet) cannot affect gradients.
    # Limit the contribution of very weak paths to a finite constant.
    barrier = F.softplus((scale - z.clamp_min(-0.45)) / temperature)
    log = (barrier * delta).sum(-1)
    return (1.0 - hinge) * 4.0 * positive + hinge * log


def rank_loss(scores, x, spec, progress, index, area, owner, where, mass):
    if spec.gap_fraction - spec.gap_band <= 0.5:
        raise ValueError("Fast recipient choice requires a majority quota")
    field = scores_to_reach(scores, x, spec)
    src, data = atoms(field, index, area, owner, where, mass)
    margin, weight = paired_sweep(
        *data,
        spec.fraction,
        spec.gap_fraction,
        spec.ink_band,
        spec.gap_band,
        spec.independent,
        spec.couple,
    )
    scale = spec.target
    if spec.cool:
        cos = torch.cos if torch.is_tensor(progress) else math.cos
        scale = scale + (0.055 - scale) * (1 + cos(math.pi * progress)) * 0.5

    # scale may be a 0-d tensor during CUDA graph replay.
    def cost(z, w):
        return expectation(z, w, scale, spec.hinge, spec.temperature)

    valid = owner >= 0
    pair = cost(margin, weight)
    loss = (pair * valid).sum() / valid.sum().clamp_min(1)
    if spec.ink_weight:
        z, order = src.sort(descending=True, dim=-1)
        v = rising(area.gather(-1, order).cumsum(-1), spec.fraction, spec.ink_band)
        return spec.gap_weight * loss + spec.ink_weight * cost(z, jumps(v)).mean()
    return spec.gap_weight * loss
