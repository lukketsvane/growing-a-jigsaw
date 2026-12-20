"""Train the success curve of two coupled area constraints.

For a fixed score budget, the exact worst-case count uses two strict signs
per gap and a common perturbation. Here we retain the path DP and the
anonymous maximum exactly. We soften the signs on margins and then those on
coverage. All areas come from raw outlines. A zero-temperature test is
provided separately and never used to break a tie in favour of a class.
"""

import math

import torch
import torch.nn.functional as F

from scripts.area import retained, transferred
from scripts.routes import connected, margins


def area_passage(reach, ink, owner, where, mass, budget=0.0, temp=0.0):
    """Return one score per original window and one per original drawing."""
    if isinstance(temp, (float, int)) and temp == 0.0:
        hits = (reach > 2.0 * budget).to(reach.dtype)
    else:
        hits = torch.sigmoid((reach - 2.0 * budget) / temp)
    share, valid = transferred(hits, owner, where, mass)
    return share, retained(hits, ink), valid


def exact(reach, ink, owner, where, mass, budget=0.0, p=0.90, q=0.75):
    """Count surviving claims, subject to finite precision in the measures."""
    share, recall, valid = area_passage(reach, ink, owner, where, mass, budget)
    a = recall.gather(1, owner.clamp_min(0))
    return valid & (share >= q) & (a >= p)


def survival(reach, spec, progress, ink, owner, where, mass):
    """Soft counts at a deterministic sequence of margins.

    A logistic margin test is followed by a logistic area test. The negative
    logarithm of the product adds the two barrier losses. A bounded term
    includes examples that are close to success, with a second branch to keep
    pressure on hard but reachable misses.
    """
    cos = torch.cos if torch.is_tensor(progress) else math.cos
    phase = 0.5 * (1.0 + cos(math.pi * progress))
    budget = 0.25 * spec.target * (1.0 - cos(2 * math.pi * 37 * progress))
    t = spec.temperature + ((0.035 - spec.temperature) * phase if spec.cool else 0.0)
    share, recall, valid = area_passage(reach, ink, owner, where, mass, budget, t)
    g = (share - spec.gap_fraction) / spec.gap_band
    r = (recall - spec.fraction) / spec.ink_band
    keep = r.gather(1, owner.clamp_min(0))
    # A gap is indivisible. The product favours improvements at a live
    # constraint when the other one is already largely satisfied.
    fail = 1.0 - torch.sigmoid(g) * torch.sigmoid(keep)
    barrier = F.softplus(-g) + spec.couple * F.softplus(-keep)
    per = spec.hinge * barrier + (1.0 - spec.hinge) * 4.0 * fail
    loss = (per * valid).sum() / valid.sum().clamp_min(1)
    # This term also protects pieces with no recess of their own.
    retain = F.softplus(-r).mean()
    return spec.gap_weight * loss + spec.ink_weight * retain


def scores_to_reach(scores, x, spec):
    if getattr(spec, "disk", 0):
        from scripts.footprints import scaled_field

        m = margins(scores)
        if spec.spread:
            m = torch.lerp(m, -F.max_pool2d(-m, 3, 1, 1), spec.spread)
        return scaled_field(m, x, spec)
    large = x[:, :, 9, :1, :1] > 0.625
    if not spec.spread:
        return connected(scores, x[:, :, 0], large, spec.steps, spec.support)
    from scripts.routes import propagate_margins

    m = margins(scores)
    # At spread=1 each point can receive any convex combination over
    # its 3 by 3 neighbourhood. The same worst-case margin occurs at a
    # vertex. Keep the centre weight one in the zero-spread control.
    worst = -F.max_pool2d(-m, 3, 1, 1)
    regional = torch.lerp(m, worst, spec.spread)
    return propagate_margins(regional, x[:, :, 0], large, spec.steps, spec.support)


def paired_risk(scores, x, spec, progress, ink, owner, where, mass):
    fields = scores_to_reach(scores, x, spec)
    return survival(fields, spec, progress, ink, owner, where, mass)
