"""An instance-specific control. Optimize the scores without learning a network.

Use exactly the development network's objective and priors for optimization,
then the same projection, SVG readback and evaluation. No vector scores or
evaluation thresholds are consulted during an optimization.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from scripts.train_routes import VARIANTS, objective
from seams.bridges import plan
from seams.competition import contest, project
from seams.field import Atlas


def problem(layout, prior, device="cpu"):
    panel = Atlas(layout, dense=True)
    views = np.stack([panel.channels(k) for k in range(len(layout.targets))])
    if prior:
        proposed = np.stack(list(plan(layout, panel, prior)))
        views = np.concatenate((views, proposed), 1)
    x = torch.as_tensor(views[None], device=device).float() / 127.0
    owner, sites = panel.coordinates_of(layout)
    if not len(owner):
        owner = np.array([-1])
        sites = np.zeros((1, 15), dtype=int)
    o = torch.as_tensor(owner[None], dtype=torch.long, device=device)
    s = torch.as_tensor(sites[None], dtype=torch.long, device=device)
    return panel, x, o, s


def quadrature(layout, side, device):
    """Use the field's own area measure without any saved puzzle split."""
    from scripts.per_gap import marks

    ink, owners, idx, mass = marks(layout, side)
    if not len(owners):
        owners = np.array([-1])
        idx = np.zeros((1, 1), dtype=int)
        mass = np.zeros((1, 1))

    def as_tensor(a, dtype):
        return torch.as_tensor(a[None], device=device, dtype=dtype)

    return (
        as_tensor(ink, torch.float32),
        as_tensor(owners, torch.long),
        as_tensor(idx, torch.long),
        as_tensor(mass, torch.float32),
    )


def solutions(
    layout,
    checkpoints=(12, 48),
    name="bid-balance",
    lr=0.045,
    scale=2,
    device="cpu",
    seed=0,
    decay=0.0,
):
    """Adam on a low-resolution displacement field. Constant LR for shared prefixes."""
    if not checkpoints or min(checkpoints) < 0 or lr <= 0 or scale < 1:
        raise ValueError("Invalid optimization schedule")
    spec = VARIANTS[name]
    if spec.spectrum or spec.trace or spec.replay:
        raise ValueError("This solver only supports dense, teacher-free losses")
    if (spec.cool or spec.risk) and len(checkpoints) > 1:
        raise ValueError("Use a time-independent criterion for shared step prefixes")
    panel, x, owner, sites = problem(layout, spec.prior, device)
    areas = quadrature(layout, panel.shape[0], device) if spec.support else ()
    origin = 0.75 * x[:, :, 10 if spec.prior else 0]
    h, w = panel.shape
    displacement = torch.zeros(
        1,
        x.size(1),
        math.ceil(h / scale),
        math.ceil(w / scale),
        device=device,
        requires_grad=True,
    )
    weights = torch.tensor(spec.weights, device=device)
    opt = torch.optim.Adam([displacement], lr=lr)
    limit = max(checkpoints)
    direction = np.random.default_rng(seed + 7719)
    for k in range(limit + 1):
        field = F.interpolate(
            displacement, size=(h, w), mode="bilinear", align_corners=False
        )
        score = origin + 0.48 * torch.tanh(field)
        if k in checkpoints:
            yield k, panel, score[0].detach().cpu().numpy()
        if k == limit:
            break
        opt.zero_grad(set_to_none=True)
        progress = (k + 1) / limit
        loss = objective(
            score, x, owner, sites, spec, weights, direction.random(), progress
        )
        if areas and spec.risk:
            from scripts.survival import paired_risk

            loss = loss + paired_risk(score, x, spec, progress, *areas)
        elif areas:
            from scripts.area import area_objective

            loss = loss + area_objective(score, x, spec, progress, *areas)
        if decay:
            loss = loss + decay * displacement.square().mean()
        loss.backward()
        opt.step()


def direct(layout, rule, seed=0, device="cpu"):
    """Read direct/<setting>/<updates>[/<rate>/<stride>/<decay>]."""
    _, method, steps, *parameters = rule.split("/")
    updates = int(steps)
    lr = float(parameters[0]) if parameters else 0.045
    scale = int(parameters[1]) if len(parameters) >= 2 else 2
    decay = float(parameters[2]) if len(parameters) >= 3 else 0.0
    _, panel, raw = next(
        solutions(layout, [updates], method, lr, scale, device, seed, decay)
    )
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite optimization scores")
    return project(layout, *contest(layout, panel, raw))
