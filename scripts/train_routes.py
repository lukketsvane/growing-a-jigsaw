"""Train the network to keep a protected route from one donor to a negative stroke."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from scripts.network import ScoreNet, export, objectives, save_checked
from scripts.routes import route_objective
from scripts.train_field import Packs, measure, predict


@dataclass(frozen=True)
class Setting:
    width: int = 12
    confluence: bool = False
    toll: float = 0.004
    replay: float = 0.0
    trace: float = 0.0
    halo: int = 1
    distill: float = 0.028
    copy: int = 0
    fade: bool = False
    retention: float = 0.0
    rounds: int = 0
    mode: int = 1
    horizon: int = 20
    retain: float = 0.40
    through: bool = False
    support: str = ""
    risk: bool = False
    spectrum: bool = False
    disk: float = 0.0
    extra: float = 0.28
    tip: int = 0
    independent: bool = True
    spread: float = 0.0
    gap_fraction: float = 0.83
    gap_band: float = 0.096
    ink_band: float = 0.045
    gap_weight: float = 0.62
    ink_weight: float = 0.32
    price: float = 0.026
    radius: int = 6
    depth: float = 0.0
    mix: float = 0.0
    two_sided: bool = False
    fraction: float = 0.90
    ink_margin: float = 0.012
    temperature: float = 0.016
    couple: float = 0.40
    hinge: float = 0.30
    cap: float = 4.0
    cool: bool = False
    flip: bool = False
    contact: str = "off"
    block: float = 0.0
    cut: float = 1.65
    ratio: float = 0.50
    smooth: int = 3
    bearings: int = 4
    softness: float = 0.021
    blind: bool = False
    prior: int = 0
    operator: str = "path"
    kind: str = "soft"
    weight: float = 0.22
    target: float = 0.045
    required: int = 12
    steps: int = 20
    # Positive IoU, positive fragments, marginal likelihood, distance, thinness, TV
    weights: tuple = (2.0, 0.20, 0.09, 3.0, 1.0, 0.16)


BASE = Setting()
VARIANTS = {
    "route": BASE,
    "point": replace(BASE, operator="point"),
    "local": replace(BASE, operator="local"),
    "all": replace(BASE, required=15),
    "loose": replace(BASE, required=9),
    "quantile": replace(BASE, kind="exact"),
    "average": replace(BASE, kind="mean"),
    "light": replace(BASE, weight=0.09),
    "firm": replace(BASE, weight=0.52),
    "wide": replace(BASE, width=24),
    "small": replace(BASE, width=8),
    "blind": replace(BASE, blind=True),
    "narrow": replace(BASE, target=0.015),
    "margin": replace(BASE, target=0.085),
    "route-only": replace(BASE, weights=(2.0, 0.20, 0.0, 3.0, 1.0, 0.16)),
    "joint-control": replace(BASE, weight=0.0),
    "rim": replace(BASE, prior=True, weight=0.57, operator="strict"),
    "guard": replace(BASE, prior=True, weight=0.48, operator="thick"),
    "cap": replace(BASE, prior=True, weight=0.75, kind="bounded"),
    "hold": replace(BASE, prior=True, weight=0.99, required=14),
    "share": replace(BASE, prior=True, weight=0.43, kind="share", target=0.017),
    "rim-share": replace(
        BASE, prior=True, weight=0.43, operator="strict", kind="share", target=0.017
    ),
    "guard-share": replace(
        BASE, prior=True, weight=0.43, operator="thick", kind="share", target=0.017
    ),
    "guard-cap": replace(BASE, prior=True, weight=0.57, operator="thick", kind="bounded"),
    "inset": replace(BASE, prior=True, weight=0.60, operator="inset"),
    "inset-cap": replace(BASE, prior=True, weight=0.84, operator="inset", kind="bounded"),
    "deep": replace(BASE, prior=True, weight=0.8, steps=32, target=0.024, kind="bounded"),
    "clean": replace(
        BASE,
        prior=True,
        weight=0.73,
        steps=28,
        target=0.018,
        kind="share",
        weights=(3.0, 0.30, 0.11, 1.0, 1.0, 0.08),
    ),
    "quarter": replace(
        BASE,
        prior=True,
        weight=0.70,
        steps=28,
        target=0.028,
        required=14,
        width=16,
        weights=(2.0, 0.20, 0.06, 1.0, 1.8, 0.07),
    ),
    "wide-guard": replace(
        BASE,
        prior=True,
        weight=0.44,
        operator="thick",
        width=16,
        weights=(3.0, 0.30, 0.12, 1.0, 1.8, 0.08),
    ),
    "bid": replace(BASE, prior=True),
    "bid-fit": replace(BASE, prior=True, weight=0.0, weights=(2.0, 0.20, 0.0, 3.0, 1.0, 0.16)),
    "bid-free": replace(BASE, prior=True, weight=0.0, weights=(2.0, 0.20, 0.30, 3.0, 1.0, 0.16)),
    "bid-local": replace(BASE, prior=True, operator="local"),
    "bid-point": replace(BASE, prior=True, operator="point"),
    "bid-strong": replace(BASE, prior=True, weight=0.48),
    "bid-light": replace(BASE, prior=True, weight=0.10),
    "bid-wide": replace(BASE, prior=True, width=24),
    "bid-all": replace(BASE, prior=True, required=15),
    "bid-pure": replace(BASE, prior=True, weights=(2.0, 0.20, 0.0, 3.0, 1.0, 0.16)),
    "bid-balance": replace(
        BASE, prior=True, weights=(3.0, 0.29, 0.20, 1.0, 0.3, 0.075), weight=0.46
    ),
    "bid-full": replace(
        BASE,
        prior=True,
        weights=(3.0, 0.29, 0.20, 1.0, 0.3, 0.075),
        weight=0.75,
        width=16,
        required=15,
    ),
}


# The alternative proposal has two channels too. It routes through the
# free surface by a shortest path instead of jumping to a nearby outline.
for key, parent in {
    "path-prior": "bid",
    "path-fit": "bid-fit",
    "path-balance": "bid-balance",
    "path-firm": "bid-strong",
    "path-hold": "hold",
    "path-share": "share",
    "path-inset": "inset",
    "path-local": "bid-local",
    "path-free": "bid-free",
    "path-cover": "quarter",
    "path-deep": "deep",
    "path-border": "clean",
}.items():
    VARIANTS[key] = replace(VARIANTS[parent], prior=2)


# Paired ablations of the positive and negative uses of the same graph.
PAIR = replace(
    BASE, prior=1, weight=0.83, target=0.024, steps=28, required=13, kind="discount", retention=0.42
)
PAIRS = {
    "pair-control": replace(PAIR, retention=0.0),
    "pair": PAIR,
    "pair-soft": replace(PAIR, retention=0.18),
    "pair-firm": replace(PAIR, retention=0.80),
    "pair-ink": replace(PAIR, retention=0.22, kind="ink"),
    "pair-quota": replace(PAIR, retention=0.33, weight=0.60, kind="quota"),
    "pair-high": replace(PAIR, retention=0.74, weight=1.35),
    "pair-thin": replace(PAIR, retention=0.56, weight=1.25, steps=20, required=12),
    "pair-recall": replace(PAIR, retention=0.45, kind="recall", weight=1.1),
    "pair-tie": replace(PAIR, retention=0.26, weight=1.22, required=14),
    "pair-solo": replace(PAIR, weight=0.73, flip=True),
    "pair-opt": replace(PAIR, weight=1.12, flip=True, width=16, kind="recall"),
    "pair-warm": replace(PAIR, retention=0.34, weight=0.97, kind="warm"),
}
VARIANTS.update(PAIRS)
VARIANTS.update({"geo-" + k: replace(v, prior=2) for k, v in PAIRS.items()})


# A second graph on the pieces themselves. Other than this added loss all
# of these paired comparisons share the same prior and rooted objective.
LOCK = replace(PAIR, retention=0.20, contact="group", block=0.66)
LOCKS = {
    "lock-control": replace(LOCK, block=0.0),
    "lock": LOCK,
    "lock-light": replace(LOCK, block=0.28),
    "lock-strong": replace(LOCK, block=1.38),
    "lock-local": replace(LOCK, contact="local"),
    "lock-root": replace(LOCK, contact="support"),
    "lock-root-strong": replace(LOCK, contact="support", block=1.35),
    "lock-wide": replace(LOCK, smooth=5, block=1.6),
    "lock-hold": replace(LOCK, cut=2.8, block=1.9),
    "lock-dense": replace(LOCK, bearings=7, ratio=0.57, block=1.3, cut=1.80),
    "lock-fine": replace(LOCK, softness=0.012, block=1.1, smooth=5),
    "lock-firm": replace(LOCK, weight=1.45, block=1.24, ratio=0.62, cut=1.16),
}
VARIANTS.update(LOCKS)


# Control both the source drawing and a recipient via a paired quota.
BOTH = replace(
    BASE,
    prior=2,
    two_sided=True,
    weight=0.57,
    retention=0.30,
    steps=32,
    target=0.016,
    required=12,
    weights=(2.0, 0.20, 0.09, 2.0, 0.8, 0.10),
)
DUAL = {
    "both": BOTH,
    "both-weak": replace(BOTH, retention=0.12),
    "both-firm": replace(BOTH, retention=0.72),
    "both-coupled": replace(BOTH, retention=0.12, couple=0.88),
    "both-cold": replace(BOTH, temperature=0.009, cool=True),
    "both-warm": replace(BOTH, temperature=0.025),
    "both-stiff": replace(BOTH, weight=0.9, required=13, retention=0.50),
    "both-strict": replace(BOTH, fraction=0.95, ink_margin=0.022),
    "both-easy": replace(BOTH, fraction=0.84, ink_margin=0.0),
    "both-tough": replace(BOTH, required=14, target=0.03, hinge=0.55),
    "both-plain": replace(BOTH, couple=0.0, retention=0.0),
    "both-cost": replace(BOTH, couple=0.6, cap=2.2, hinge=0.60, flip=True),
    "both-flip": replace(BOTH, flip=True, required=13, width=16),
    "both-lock": replace(BOTH, block=0.58, contact="group"),
    "both-lock-firm": replace(BOTH, block=1.5, contact="group", smooth=5),
}
VARIANTS.update(DUAL)
VARIANTS.update({"plain-" + k: replace(v, prior=1) for k, v in DUAL.items()})


# Feed a shared representation of rooted access back into the scorer.
RETURN = replace(VARIANTS["path-balance"], rounds=2, mode=1)
EXCHANGE = {
    "return": RETURN,
    "return-prior": replace(RETURN, rounds=1),
    "return-self": replace(RETURN, mode=0),
    "return-local": replace(RETURN, mode=2),
    "return-margin": replace(RETURN, mode=3),
    "return-grad": replace(RETURN, through=True),
    "return-multi": replace(RETURN, rounds=3, retain=0.57),
    "return-lock": replace(
        RETURN, retention=0.2, weight=0.80, kind="discount", contact="group", block=0.74
    ),
    "return-both": replace(BOTH, rounds=2),
    "return-both-grad": replace(BOTH, rounds=2, through=True),
    "return-wide": replace(RETURN, width=16, weight=0.67, required=13),
    "return-short": replace(RETURN, horizon=12),
    "return-tall": replace(RETURN, horizon=32),
    "return-thin": replace(VARIANTS["geo-pair-thin"], rounds=2),
}
VARIANTS.update(EXCHANGE)
VARIANTS.update({"line-" + k: replace(v, prior=1) for k, v in EXCHANGE.items()})
VARIANTS.update({"bare-" + k: replace(v, prior=0) for k, v in EXCHANGE.items()})


# Hold the architecture and the proposed paths fixed. The teacher knows
# areas of the input masks and windows but has no completed partition.
AREA = replace(
    BASE,
    prior=2,
    steps=32,
    support="path",
    weight=0.13,
    temperature=0.013,
    fraction=0.925,
    couple=0.18,
    target=0.019,
    weights=(2.0, 0.15, 0.06, 2.0, 0.7, 0.095),
)
AREA_RUNS = {
    "area": AREA,
    "area-plain": replace(AREA, support="raw", temperature=0.025),
    "area-local": replace(AREA, support="local"),
    "area-point": replace(AREA, support="point"),
    "area-nofill": replace(AREA, radius=0),
    "area-strict": replace(AREA, support="strict"),
    "area-open": replace(AREA, weight=0.26, ink_weight=0.16, gap_weight=0.92),
    "area-pure": replace(AREA, weight=0.0),
    "area-direct": replace(AREA, weight=0.0, ink_weight=0.55, gap_weight=1.1),
    "area-flat": replace(
        AREA, weight=0.0, ink_weight=0.55, gap_weight=1.1, support="raw", temperature=0.022
    ),
    "area-easy": replace(AREA, ink_weight=0.22, fraction=0.885, gap_weight=0.90),
    "area-sharp": replace(AREA, temperature=0.006, cool=True, ink_band=0.033, gap_band=0.07),
    "area-long": replace(AREA, price=0.015, radius=9, depth=0.16),
    "area-blend": replace(AREA, mix=0.12),
    "area-lax": replace(AREA, ink_weight=0.095, fraction=0.92, gap_weight=0.85),
    "area-couple": replace(AREA, couple=0.75, ink_weight=0.08, gap_weight=0.95),
}
VARIANTS.update(AREA_RUNS)
VARIANTS.update({"line-" + k: replace(v, prior=1) for k, v in AREA_RUNS.items()})
VARIANTS.update({"bare-" + k: replace(v, prior=0) for k, v in AREA_RUNS.items()})


# The area target on the grid is measured independently from the final SVG.
RISK = replace(
    AREA,
    risk=True,
    required=12,
    weight=0.27,
    fraction=0.90,
    gap_fraction=0.75,
    hinge=0.33,
    couple=0.32,
    gap_weight=0.62,
    ink_weight=0.17,
    gap_band=0.07,
    ink_band=0.039,
    target=0.024,
    temperature=0.010,
    cool=True,
)
RISKS = {
    "risk": RISK,
    "risk-local": replace(RISK, support="local", operator="local"),
    "risk-point": replace(RISK, support="point", operator="point"),
    "risk-clean": replace(RISK, target=0.0),
    "risk-wide": replace(RISK, target=0.055),
    "risk-free": replace(RISK, weight=0.0),
    "risk-raw": replace(RISK, weight=0.0, support="point"),
    "risk-donor": replace(RISK, couple=0.0, ink_weight=0.0),
    "risk-all": replace(RISK, hinge=1.0, gap_weight=0.41),
    "risk-shift": replace(RISK, spread=1.0),
    "risk-blur": replace(RISK, spread=0.38),
    "risk-ink": replace(RISK, ink_weight=0.26, fraction=0.84),
    "risk-warm": replace(RISK, temperature=0.021, cool=False),
    "risk-tight": replace(RISK, temperature=0.007, gap_band=0.055, ink_band=0.025),
    "risk-firm": replace(RISK, weight=0.6, gap_weight=1.0, ink_weight=0.2, fraction=0.86),
    "risk-count": replace(RISK, hinge=0.08, gap_weight=0.91, weight=0.35, fraction=0.86),
}
VARIANTS.update(RISKS)
VARIANTS.update({"line-" + k: replace(v, prior=1) for k, v in RISKS.items()})
VARIANTS.update({"bare-" + k: replace(v, prior=0) for k, v in RISKS.items()})


# Exact integration over thresholds. The coefficient couple is the fraction
# of the paired utility replaced by its donor-only counterpart.
SPECTRUM = replace(
    RISK,
    risk=False,
    spectrum=True,
    target=0.024,
    gap_band=0.18,
    ink_band=0.075,
    temperature=0.046,
    gap_weight=0.60,
    ink_weight=0.19,
    hinge=0.45,
    weight=0.22,
    couple=0.22,
    cool=True,
)
SPECTRA = {
    "sweep": SPECTRUM,
    "sweep-pair": replace(SPECTRUM, couple=0.0),
    "sweep-shared": replace(SPECTRUM, independent=False),
    "sweep-exact": replace(SPECTRUM, couple=0.0, hinge=0.0, weight=0.22),
    "sweep-alone": replace(SPECTRUM, weight=0.0),
    "sweep-narrow": replace(SPECTRUM, ink_band=0.035, gap_band=0.075),
    "sweep-point": replace(SPECTRUM, support="point", operator="point"),
    "sweep-local": replace(SPECTRUM, support="local", operator="local"),
    "sweep-raw": replace(SPECTRUM, weight=0.0, support="point"),
    "sweep-free": replace(SPECTRUM, fraction=0.86, ink_band=0.10, ink_weight=0.125),
    "sweep-open": replace(SPECTRUM, fraction=0.865, ink_band=0.11, weight=0.41, gap_weight=1.1),
    "sweep-late": replace(SPECTRUM, target=0.011, hinge=0.30),
    "sweep-budget": replace(SPECTRUM, cool=False, target=0.040),
}
VARIANTS.update(SPECTRA)
VARIANTS.update({"bare-" + k: replace(v, prior=0) for k, v in SPECTRA.items()})


DISK = replace(RISK, disk=1.10)
DISKS = {
    "disk": DISK,
    "disk-sharp": replace(DISK, disk=1.0, extra=0.05),
    "disk-wide": replace(DISK, disk=1.18, extra=0.40),
    "disk-tip": replace(DISK, tip=1),
    "disk-long": replace(DISK, tip=2),
    "disk-joint": replace(DISK, tip=1, weight=0.0),
    "disk-plus": replace(DISK, tip=1, weight=0.38, fraction=0.86, gap_weight=0.95),
    "disk-sweep": replace(SPECTRUM, disk=1.1),
    "disk-taper": replace(SPECTRUM, disk=1.1, tip=1),
}
VARIANTS.update(DISKS)


TUTOR = replace(RISK, replay=0.075, trace=0.11)
TUTORS = {
    "edit": TUTOR,
    "copy": replace(TUTOR, copy=1),
    "edit-only": replace(TUTOR, trace=0.0, halo=0, replay=0.073),
    "edit-centre": replace(TUTOR, halo=0, replay=0.116),
    "edit-broad": replace(TUTOR, halo=3, replay=0.14),
    "edit-light": replace(TUTOR, replay=0.022, trace=0.058),
    "edit-pure": replace(TUTOR, support="", weight=0.0, trace=0.75, replay=0.10),
    "edit-fade": replace(TUTOR, fade=True, replay=0.25, trace=0.32),
    "edit-guide": replace(TUTOR, replay=0.0, trace=0.33),
    "edit-both": replace(BOTH, replay=0.055, trace=0.15),
    "edit-flat": replace(AREA_RUNS["area-plain"], replay=0.065, trace=0.13),
    "edit-deep": replace(TUTOR, width=16),
}
VARIANTS.update(TUTORS)


# The final tip can be narrower than the material joining it to its root.
# Vary the two scales independently, keeping network size and the pitch fixed.
ARM = replace(DISK, tip=2)
ARM_RUNS = {
    "arm-short": replace(ARM, tip=1),
    "arm": ARM,
    "arm-three": replace(ARM, tip=3),
    "arm-four": replace(ARM, tip=4),
    "arm-thin": replace(ARM, disk=0.95, extra=0.14),
    "arm-thick": replace(ARM, disk=1.20, extra=0.40),
    "arm-wide": replace(ARM, width=16),
    "arm-deep": replace(ARM, width=24),
    "arm-clean": replace(ARM, weight=0.0),
    "arm-point": replace(ARM, weight=0.0, disk=0.0, support="point", operator="point"),
    "arm-paired": replace(ARM, weight=0.08, couple=0.11),
    "arm-pressure": replace(ARM, weight=0.42, hinge=0.18),
    "arm-knuckle": replace(ARM, weight=0.14, hinge=0.15, gap_weight=0.94, ink_weight=0.30),
    "arm-tight": replace(ARM, gap_band=0.045, ink_band=0.03, temperature=0.008),
    "arm-loose": replace(ARM, gap_band=0.10, ink_band=0.05, fraction=0.865),
    "arm-offset": replace(ARM, spread=0.55),
    "arm-replay": replace(ARM, replay=0.06, trace=0.11),
    "arm-return": replace(ARM, rounds=2),
}
VARIANTS.update(ARM_RUNS)
SPINES = {
    "spine": replace(SPECTRUM, disk=1.10, tip=2),
    "spine-loose": replace(SPECTRA["sweep-free"], disk=1.10, tip=2),
    "spine-pair": replace(SPECTRUM, disk=1.10, tip=2, couple=0.0, weight=0.14),
    "spine-aux": replace(SPECTRUM, disk=1.10, tip=2, weight=0.0),
    "spine-plain": replace(SPECTRUM, disk=1.10, tip=2, couple=0.0, hinge=0.0),
    "spine-lean": replace(SPECTRUM, disk=1.10, tip=2, hinge=0.17),
    "spine-point": replace(SPECTRUM, weight=0.0, operator="point", support="point"),
}
VARIANTS.update(SPINES)


FLOW = replace(ARM, confluence=True)
FLOWS = {
    "flood": FLOW,
    "flood-local": replace(FLOW, mode=0),
    "flood-one": replace(FLOW, mode=2),
    "flood-separate": replace(FLOW, mode=3),
    "flood-thin": replace(FLOW, mode=4),
    "flood-reverse": replace(FLOW, mode=5),
    "flood-short": replace(FLOW, horizon=10),
    "flood-long": replace(FLOW, horizon=30),
    "flood-free": replace(FLOW, toll=0.0),
    "flood-price": replace(FLOW, toll=0.010),
    "flood-wide": replace(FLOW, width=16),
    "flood-clean": replace(FLOW, weight=0.0),
    "flood-plain": replace(FLOW, risk=False, weight=0.0, support=""),
    "flood-point": replace(FLOW, disk=0.0, weight=0.0, support="point", operator="point"),
    "flood-rank": replace(SPINES["spine"], confluence=True),
    "flood-narrow": replace(FLOW, width=8),
    "flood-bare": replace(FLOW, prior=0),
    "flood-bridge": replace(FLOW, prior=1),
}
VARIANTS.update(FLOWS)


def point_control(setting):
    """Change reachability alone, including its occurrence in the auxiliary loss."""
    return replace(setting, support="point", operator="point", disk=0.0, tip=0)


# A single reflection or quarter turn applies to all materials and labels.
# These trials reuse the original 512 sheets and their exact quadrature.
COMPASS = {
    "tip-control": point_control(ARM),
    "pair-control": point_control(ARM_RUNS["arm-paired"]),
    "loose-control": point_control(ARM_RUNS["arm-loose"]),
    "pressure-control": point_control(ARM_RUNS["arm-pressure"]),
    "knuckle-control": point_control(ARM_RUNS["arm-knuckle"]),
    "pair-short": replace(ARM_RUNS["arm-paired"], tip=0),
    "pair-aux": replace(ARM_RUNS["arm-paired"], weight=0.0),
    "pair-free": replace(ARM_RUNS["arm-paired"], couple=0.0, ink_weight=0.0),
    "pair-plain": replace(ARM_RUNS["arm-paired"], prior=0),
    "pair-raw": replace(
        ARM_RUNS["arm-paired"], support="point", operator="point", disk=0.0, tip=0, prior=0
    ),
    "thin-control": point_control(FLOWS["flood-thin"]),
    "spine-control": point_control(SPINES["spine"]),
}
VARIANTS.update(COMPASS)
for key in (
    "arm-point",
    "arm-clean",
    "arm-paired",
    "pair-control",
    "area-plain",
    "risk",
    "disk-long",
    "arm-knuckle",
    "arm-three",
    "arm-return",
    "arm-wide",
    "arm-deep",
    "spine",
    "spine-aux",
    "spine-control",
    "disk-taper",
    "flood-thin",
    "pair-plain",
    "pair-raw",
    "arm-pressure",
):
    VARIANTS["turn-" + key] = replace(VARIANTS[key], flip=True)


def objective(scores, x, owner, sites, spec, coeff, orientation=0.0, progress=1.0):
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

            loss = loss + spec.block * movement(scores, maps, spec, orientation)
        loss = loss + spec.weight * negative + spec.retention * positive
    elif spec.weight:
        route = route_objective(
            scores,
            x,
            owner,
            sites,
            operator=spec.operator,
            steps=spec.steps,
            required=spec.required,
            kind=spec.kind,
            target=spec.target,
        )[0]
        loss = loss + spec.weight * route
    return loss


def train(args, train_set, dev, trial, seed, integrals=None):
    spec = VARIANTS[trial]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    augment = np.random.default_rng(seed + 6612)
    direction = np.random.default_rng(seed + 7719)
    device = train_set.x.device
    if spec.confluence:
        from scripts.confluence import Confluence

        net = Confluence(spec.width, spec.prior, spec.mode, spec.horizon, spec.toll)
    elif spec.rounds:
        from scripts.exchange import Exchange

        net = Exchange(
            spec.width, spec.prior, spec.rounds, spec.mode, spec.horizon, spec.retain, spec.through
        )
    else:
        net = ScoreNet(spec.width, spec.blind, spec.prior)
    net = net.to(device=device, memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in net.parameters())
    coeff = torch.tensor(spec.weights, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00012)
    start = time.perf_counter()
    run = args.out / f"{trial}-{seed}"
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    # Only the forward, backward and clipping operations are captured. AdamW
    # and its scheduler run as usual, including one update per warmup batch.
    use_graph = getattr(args, "graph", False)
    graph = None

    examples = None
    if spec.replay or spec.trace:
        with np.load(args.root / f"train-{args.side}" / "tutor.npz", allow_pickle=False) as archive:
            labels = archive["labels"]
            from scripts.synthetic import BASE

            if labels.shape != (train_set.n, 2, *train_set.x.shape[-2:]) or not np.array_equal(
                archive["seeds"], np.arange(train_set.n) + BASE["train"]
            ):
                raise ValueError("Check training order and tutor dimensions")
            examples = torch.tensor(labels, device=device)

    def backward(x, owner, sites, orientation, progress, *areas):
        scores = predict(net, x, amp=amp)
        loss = objective(scores, x, owner, sites, spec, coeff, orientation, progress)
        if examples is not None:
            from scripts.tutor import advice

            loss = loss + advice(scores, areas[-1], spec, progress)
            areas = areas[:-1]
        if areas and spec.spectrum:
            from scripts.spectrum import rank_loss

            loss = loss + rank_loss(scores, x, spec, progress, *areas)
        elif areas and spec.risk:
            from scripts.survival import paired_risk

            loss = loss + paired_risk(scores, x, spec, progress, *areas)
        elif areas:
            from scripts.area import area_objective

            loss = loss + area_objective(scores, x, spec, progress, *areas)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)

    rows = []
    for step in range(1, args.steps + 1):
        ids = rng.integers(train_set.n, size=args.batch)
        x, owner, sites = train_set.batch(ids)
        areas = integrals.batch(ids) if spec.support else ()
        if examples is not None:
            areas = (*areas, examples[ids])
        if spec.flip:
            from scripts.reciprocal import shift
            from scripts.symmetry import measures

            turn = int(augment.integers(8))
            if areas:
                if examples is not None:
                    raise ValueError("Cannot transform the tutor labels")
                areas = measures(areas, x.size(-1), turn)
            x, owner, sites = shift(x, owner, sites, turn)
        offset = direction.random() if spec.block else 0.0
        if not use_graph or step <= 5:
            backward(x, owner, sites, offset, step / args.steps, *areas)
        else:
            if graph is None:
                # Keep the buffers, weights and gradient allocations alive for
                # all replays. A re-capture for every new shape is avoided by
                # using full batches and one static spatial shape.
                X, O, S = (t.contiguous() for t in (x, owner, sites))
                Q = tuple(t.contiguous() for t in areas)
                angle = torch.tensor(offset, device=device)
                clock = torch.tensor(step / args.steps, device=device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
                    backward(X, O, S, angle, clock, *Q)
            else:
                X.copy_(x)
                O.copy_(owner)
                S.copy_(sites)
                for dst, src in zip(Q, areas):
                    dst.copy_(src)
                angle.fill_(offset)
                clock.fill_(step / args.steps)
            graph.replay()
        opt.step()
        sched.step()
        if step in (1, args.steps) or step % args.report == 0:
            metrics = measure(dev, net, args.batch)
            with torch.no_grad():
                counts = []
                for i in range(0, dev.n, args.batch):
                    a, b, c = dev.batch(slice(i, i + args.batch))
                    counts.append(torch.stack(route_objective(predict(net, a), a, b, c)[1:]))
                eligible, total, accessible = torch.stack(counts).sum(0).tolist()
            if not np.isfinite(metrics["losses"]).all():
                raise RuntimeError(f"Nonfinite result at update {step}")
            entry = dict(
                trial=trial,
                seed=seed,
                step=step,
                params=parameters,
                bf16=amp,
                graph=use_graph,
                seconds=round(time.perf_counter() - start, 3),
                certified=round(eligible / total, 5),
                accessible=accessible,
                **metrics,
            )
            rows.append(entry)
            print(json.dumps(entry), flush=True)
            if args.keep_steps and step != args.steps and step > 1:
                export(net, run.parent / f"{run.name}-{step}.npz")
    export(net, run.with_suffix(".npz"))
    rows[-1]["sha256"] = hashlib.sha256(run.with_suffix(".npz").read_bytes()).hexdigest()
    rows[-1]["setting"] = asdict(spec)
    save_checked(run.with_suffix(".json"), json.dumps(rows, indent=2).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/tensors"))
    parser.add_argument("--out", type=Path, default=Path("work/routes"))
    parser.add_argument("--device")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic kernels on this stack, failing on unsupported operations.",
    )
    parser.add_argument("--trials", choices=VARIANTS, nargs="+", default=["route"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1441])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--report", type=int, default=300)
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--keep-steps", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument(
        "--graph", action="store_true", help="Replay fixed-shape CUDA training passes"
    )
    args = parser.parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.graph and not args.device.startswith("cuda"):
        parser.error("--graph requires a CUDA device")
    if min(args.steps, args.report, args.batch) < 1:
        parser.error("--steps, --report and --batch must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    if len({VARIANTS[t].prior for t in args.trials}) != 1:
        parser.error("Use separate runs for models with and without bridge inputs")
    prior = VARIANTS[args.trials[0]].prior
    train_set = Packs(args.root / f"train-{args.side}", args.device, prior)
    dev = Packs(args.root / f"valid-{args.side}", args.device, prior)
    integrals = None
    if any(VARIANTS[t].support for t in args.trials):
        from scripts.area import Integrals

        if any(VARIANTS[t].spectrum for t in args.trials):
            if any(not VARIANTS[t].spectrum and VARIANTS[t].support for t in args.trials):
                parser.error("Use separate runs for sparse and dense ink measures")
            from scripts.spectrum import Sparse

            integrals = Sparse(args.root / f"train-{args.side}", args.device)
        else:
            integrals = Integrals(args.root / f"train-{args.side}", args.device)
        if len(integrals.owner) != train_set.n:
            parser.error("Training and quadrature packs differ")
    for seed in args.seeds:
        for trial in args.trials:
            if not args.graph:
                train(args, train_set, dev, trial, seed, integrals)
                continue
            # Warmup must happen on a non-default stream, too.
            stream = torch.cuda.Stream(device=args.device)
            default = torch.cuda.current_stream(args.device)
            stream.wait_stream(default)
            with torch.cuda.stream(stream):
                train(args, train_set, dev, trial, seed, integrals)
            default.wait_stream(stream)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
