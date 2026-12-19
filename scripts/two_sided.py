"""An opening has two obligations. Its owner keeps ink and a stranger reaches in.

Training uses smooth deficits on the two fractions. Evaluation of the discrete
claim, below, uses only ordered bottleneck margins. No fitted calibration and
no choice of a particular donor by a human is required.
"""
import math
import torch
import torch.nn.functional as F

from scripts.routes import connected, witness


def protected_ink(reachable, ink, fraction=.90):
    """Margin that reaches ceil(fraction * target size) actual ink sites.

    An empty drawing gets no certificate. Inaccessible sites count as misses.
    Each positive margin certifies a path to the *same* root for every site.
    """
    if not 0. < fraction <= 1.:
        raise ValueError("Invalid retention quota")
    n = ink.sum((-1, -2))
    order = reachable.masked_fill(~ink, -torch.inf).flatten(2).sort(-1, descending=True).values
    # Round up in integers for exact tenths and avoid ceil(90.00000001).
    quota = (n.double()*fraction-1.e-10).ceil().long().clamp(min=1)
    return order.gather(2, (quota-1).unsqueeze(-1)).squeeze(-1)


def certificate(maps, ink, owners, sites, required=12, fraction=.90):
    """Bottleneck for an anonymous routed donor AND the owner's retained ink."""
    d, _, _, valid = witness(maps, owners, sites, required)
    a = protected_ink(maps, ink, fraction)
    both = torch.minimum(d, a.gather(1, owners.clamp_min(0)))
    return both.masked_fill(~valid, -torch.inf), d, a


def deficits(scores, x, owners, sites, spec, progress=1.):
    """A penalty per drawing and a coupled penalty per negative stroke."""
    ink = x[:, :, 0] > 0
    maps = connected(scores, x[:, :, 0], x[:, :, 9, :1, :1] > .625,
                     spec.steps, spec.operator)
    cert, ordered, forbidden, keep = witness(maps, owners, sites, spec.required)
    good = torch.isfinite(cert) & keep
    scale = spec.temperature
    if spec.cool:
        cosine = torch.cos if torch.is_tensor(progress) else math.cos
        scale = .035+(scale-.035)*(.5-.5*cosine(math.pi*progress))
    # Count the annotated ink, including pixels geographically out of reach.
    count = ink.sum((-1, -2)).clamp_min(1)
    hit = torch.sigmoid((maps-spec.ink_margin)/scale)
    coverage = (hit*ink).sum((-1, -2))/count
    failure = (spec.fraction-coverage)/.055
    miss = F.softplus(failure)
    aid = F.softplus((spec.ink_margin-maps.clamp(min=-.25))/.04)
    tail = (ink*aid).sum((-1, -2))/count

    # A relaxed count tolerates different unreachable samples on each stroke.
    # Retain a weak margin term to resolve the direction of saturated errors.
    p = torch.sigmoid((ordered-spec.target)/scale)
    shortage = F.softplus((spec.required/ordered.size(2)-p.mean(2))/.105)
    nearest = F.softplus((spec.target-ordered[:, :, :spec.required].clamp(min=-.28))/.04)
    bound = .50*nearest[:, :, -1]+.50*nearest.mean(2)
    per = torch.lerp(shortage, bound, spec.hinge)
    donor = per.masked_fill(forbidden, 1.e4).amin(-1)
    here = miss.gather(1, owners.clamp_min(0))
    # The coupling interpolates between a sum and an exact worst obligation.
    mixed = (1.-spec.couple)*donor + spec.couple*torch.maximum(donor, here)
    if spec.cap > 0:
        mixed = .12*mixed+.88*spec.cap*torch.tanh(mixed/spec.cap)
    loss = (mixed*good).sum()/good.sum().clamp(min=1)
    return loss, (miss+.35*tail).mean(), maps
