"""An instance-specific control. Optimize the scores without learning a network.

Use exactly the development network's objective and priors for optimization,
then the same projection, SVG readback and evaluation. No vector scores or
evaluation thresholds are consulted during an optimization.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from seams.field import Atlas
from seams.competition import contest, project
from seams.bridges import plan
from scripts.train_routes import VARIANTS, objective


def problem(layout, prior, device="cpu"):
    panel = Atlas(layout, dense=True)
    views = np.stack([panel.channels(k) for k in range(len(layout.targets))])
    if prior:
        proposed = np.stack(list(plan(layout, panel, prior)))
        views = np.concatenate((views, proposed), 1)
    x = torch.as_tensor(views[None], device=device).float()/127.
    owner, sites = panel.coordinates_of(layout)
    if not len(owner):
        owner = np.array([-1])
        sites = np.zeros((1, 15), dtype=int)
    o = torch.as_tensor(owner[None], dtype=torch.long, device=device)
    s = torch.as_tensor(sites[None], dtype=torch.long, device=device)
    return panel, x, o, s


def solutions(layout, checkpoints=(12, 48), name="bid-balance", lr=.045, scale=2,
              device="cpu", seed=0, decay=0.):
    """Adam on a low-resolution displacement field. Constant LR for shared prefixes."""
    if not checkpoints or min(checkpoints) < 0 or lr <= 0 or scale < 1:
        raise ValueError("Invalid optimization schedule")
    spec = VARIANTS[name]
    if spec.cool:
        raise ValueError("Use a time-independent criterion for shared step prefixes")
    panel, x, owner, sites = problem(layout, spec.prior, device)
    origin = .75*x[:, :, 10 if spec.prior else 0]
    h, w = panel.shape
    displacement = torch.zeros(1, x.size(1), math.ceil(h/scale), math.ceil(w/scale),
                               device=device, requires_grad=True)
    weights = torch.tensor(spec.weights, device=device)
    opt = torch.optim.Adam([displacement], lr=lr)
    limit = max(checkpoints)
    direction = np.random.default_rng(seed+7719)
    for k in range(limit+1):
        field = F.interpolate(displacement, size=(h, w), mode="bilinear", align_corners=False)
        score = origin+.48*torch.tanh(field)
        if k in checkpoints:
            yield k, panel, score[0].detach().cpu().numpy()
        if k == limit:
            break
        opt.zero_grad(set_to_none=True)
        loss = objective(score, x, owner, sites, spec, weights, direction.random())
        if decay:
            loss = loss + decay*displacement.square().mean()
        loss.backward()
        opt.step()


def direct(layout, rule, seed=0, device="cpu"):
    """Read direct/<setting>/<updates>[/<rate>/<stride>/<decay>]."""
    _, method, steps, *parameters = rule.split("/")
    updates = int(steps)
    lr = float(parameters[0]) if parameters else .045
    scale = int(parameters[1]) if len(parameters) >= 2 else 2
    decay = float(parameters[2]) if len(parameters) >= 3 else 0.
    _, panel, raw = next(solutions(layout, [updates], method, lr, scale, device, seed, decay))
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite optimization scores")
    return project(layout, *contest(layout, panel, raw))
