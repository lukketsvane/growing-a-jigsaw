"""Train through a competition of rooted, finite-width regions.

The price of claiming a site with a given drawing equals the least one-sided
score correction that would connect a footprint to its root. The correction
can instead buy a shorter reach from a nearby footprint. Both the correction
and the distance are measured on the same board. There are no donor labels.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from scripts.network import stroke_logits
from scripts.routes import connected


class Integrals:
    """Precomputed quadrature of the positive drawing and full negative windows."""

    def __init__(self, path, device):
        def read(a, dtype):
            return torch.as_tensor(a, device=device, dtype=dtype)

        self.ink = read(np.load(path / "ink.npy"), torch.uint8)
        with np.load(path / "integrals.npz") as z:
            self.owner = read(z["owner"], torch.long)
            self.where = read(z["ids"], torch.int32)
            self.mass = read(z["mass"], torch.float32)
        if self.mass.shape[:2] != self.owner.shape or self.mass.shape != self.where.shape:
            raise ValueError("Invalid training quadrature")

    def batch(self, indices):
        return (
            self.ink[indices].float() / 255.0,
            self.owner[indices],
            self.where[indices].long(),
            self.mass[indices],
        )


def envelope(reach, price, radius, depth=0.0):
    """Negative correction cost, allowing at most radius king steps.

    With depth=0, this is the negative infimal convolution of relu(-reach)
    and the graph distance times price. Positive depth uses a different
    comparison, putting a premium on interiors with excess margin.
    """
    merit = torch.minimum(reach, torch.zeros_like(reach))
    if depth:
        merit = merit + depth * reach.clamp_min(0.0)
    for _ in range(radius):
        merit = torch.maximum(merit, F.max_pool2d(merit, 3, 1, 1) - price)
    return merit


def retained(p, ink):
    """Mean foreground belonging to the original owner, per piece."""
    return (p * ink).sum((-2, -1)) / ink.sum((-2, -1)).clamp_min(1.0e-6)


def transferred(p, owner, where, mass):
    """Mass of the most successful admissible owner, including clipped marks."""
    sample, forbidden, valid = stroke_logits(p, owner, where)
    parts = (sample * mass.unsqueeze(-1)).sum(2)
    single = parts.masked_fill(forbidden, -1.0).amax(-1)
    return single.masked_fill(~valid, 0.0), valid


def paired(single, recall, owner, valid, spec):
    """Count a weak mark only when the illustration around it survives."""
    source = recall.gather(1, owner.clamp_min(0))
    miss = F.softplus((spec.gap_fraction - single) / spec.gap_band)
    debt = F.softplus((spec.fraction - source) / spec.ink_band)
    mixture = (1.0 - spec.couple) * miss + spec.couple * torch.maximum(miss, debt)
    if spec.cap > 0.0:
        mixture = 0.14 * mixture + 0.86 * spec.cap * torch.tanh(mixture / spec.cap)
    active = valid.float()
    loss = (mixture * active).sum() / active.sum().clamp_min(1)
    positive = F.softplus((spec.fraction - recall) / spec.ink_band).mean()
    return spec.gap_weight * loss + spec.ink_weight * positive


def observation(scores, x, spec, progress):
    """Ablations expose the same area criterion to alternative decoders."""
    large = x[:, :, 9, :1, :1] > 0.625
    if spec.support == "raw":
        return torch.softmax(scores / spec.temperature, 1)
    op = spec.support
    maps = connected(scores, x[:, :, 0], large, spec.steps, op)
    if spec.support == "point" and not spec.radius:
        logits = maps
    else:
        logits = envelope(maps, spec.price, spec.radius, spec.depth)
    if spec.mix:
        # lerp computes a + w*(b-a). At unreachable sites a=-inf,
        # so this would turn a legitimate absence into a NaN.
        if not 0.0 < spec.mix <= 1.0:
            raise ValueError("Mixture weights must lie between zero and one")
        logits = scores if spec.mix == 1.0 else (1.0 - spec.mix) * logits + spec.mix * scores
    tau = spec.temperature
    if spec.cool:
        cosine = torch.cos if torch.is_tensor(progress) else math.cos
        tau = tau + (0.028 - tau) * 0.5 * (1 + cosine(math.pi * progress))
    missing = torch.isneginf(logits).all(1, keepdim=True)
    probability = torch.softmax(logits.masked_fill(missing, 0.0) / tau, 1)
    return probability.masked_fill(missing, 0.0)


def area_objective(scores, x, spec, progress, ink, owner, where, mass):
    p = observation(scores, x, spec, progress)
    single, valid = transferred(p, owner, where, mass)
    recall = retained(p, ink)
    return paired(single, recall, owner, valid, spec)
