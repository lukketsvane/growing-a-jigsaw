"""Learn where material can reach a recess and which neighbour can serve it.

Two scalar messages run on a half-resolution lattice inside the network.
The forward message starts under the candidate drawing. The return message
starts in recesses of the other drawings, with a value that depends on the
other candidates' forward messages. Both fields share a learned capacity.
"""

import torch
import torch.nn.functional as F
from torch import nn

from scripts.exchange import rival
from scripts.network import ScoreNet, conv
from scripts.routes import margins


def diffuse(capacity, initial, steps, toll):
    """Best bottleneck after charging each earlier site for the remaining distance."""
    v = initial
    for _ in range(steps):
        v = torch.maximum(v, torch.minimum(capacity, F.max_pool2d(v, 3, 1, 1) - toll))
    return v


def messages(source, foreign, prior, kernels, horizon, toll, mode):
    """The first three channels predict ownership, usable width and demand."""
    raw, guard, value = kernels.unbind(2)
    a = 0.75 * prior + 0.25 * raw.tanh()
    m = margins(a)
    c = (m * 0.46 + 0.165 * guard.tanh()).clamp(-0.74, 0.74)
    if mode != 4:
        c = -F.max_pool2d(-c, 3, 1, 1)
    if mode in (0, 5):
        reach = c
    else:
        root = source.flatten(2).argmax(-1, keepdim=True)
        seed = torch.zeros_like(source, dtype=torch.bool).flatten(2)
        seed.scatter_(2, root, True)
        start = torch.where(seed.view_as(source), c, -0.75)
        reach = diffuse(c, start, horizon, toll)
    other = rival(reach)
    offer = 0.24 * value.tanh()
    if mode != 3:
        offer = offer + 0.46 * (reach - other)
    target = torch.minimum(c, offer.clamp(-0.74, 0.74))
    demand = torch.where(foreign > 0.125, target, -0.75)
    if mode == 0:
        back = demand
    elif mode == 2:
        back = reach
    else:
        back = diffuse(c, demand, horizon, toll)
    through = torch.minimum(reach, back)
    threat = rival(through)
    return (
        torch.stack([a - 0.75 * prior, m, c, reach, other, back, through, threat], 2)
        .mul(5.0)
        .clamp(-1.0, 1.0)
    )


class Confluence(ScoreNet):
    """A single U-shaped pass with competition between encoder and decoder."""

    collective = True

    def __init__(self, width=12, prior=2, mode=1, horizon=20, toll=0.004):
        super().__init__(width, False, prior)
        self.mode = int(mode)
        self.horizon = int(horizon)
        self.toll = float(toll)
        self.mix = conv(3 * width + 8, width)
        self.predictors = nn.Conv2d(width * 3, 3, kernel_size=1)

    def metadata(self):
        return dict(
            format=5, prior=int(self.prior), mode=self.mode, horizon=self.horizon, toll=self.toll
        )

    def forward(self, x):
        raise ValueError("This network takes all candidates at once. Use board(x).")

    def board(self, x, amp=False):
        b, n, c, h, w = x.shape
        u = x.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
            fine = self.local(u)
            coarse = self.halfway(fine)
            context = F.interpolate(self.context(coarse), scale_factor=2)
            blend = torch.cat([coarse, context], 1)
            kernels = self.predictors(blend)
        k = kernels.float().reshape(b, n, 3, h // 2, w // 2)
        source = F.avg_pool2d(x[:, :, 0], 2)
        rival_slots = F.max_pool2d(x[:, :, 6], 2)
        base = x[:, :, 10 if self.prior else 0]
        prior = F.avg_pool2d(base, 2)
        route = messages(source, rival_slots, prior, k, self.horizon, self.toll, self.mode)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
            d = self.mix(torch.cat([blend, route.flatten(0, 1)], 1))
            e = self.fine(torch.cat([fine, F.interpolate(d, scale_factor=2)], 1))
            change = self.residual(e).tanh().reshape(b, n, h, w)
        return 0.75 * base + 0.48 * change.float()
