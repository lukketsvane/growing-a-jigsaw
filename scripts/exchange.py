"""Learn a correction to a candidate field, with rooted feedback across pieces."""
import torch
from scripts.routes import connected, margins
from scripts.network import ScoreNet


def rival(values):
    top, idx = values.max(dim=1, keepdim=True)
    ids = torch.arange(values.size(1), device=values.device)[None, :, None, None]
    first = ids == idx
    second = values.masked_fill(first, -torch.inf).amax(1, keepdim=True)
    return torch.where(first, second, top)


def feedback(x, z, origin, mode, horizon):
    """The seven messages and one memory channel shared at every round."""
    change = ((z-origin)/.30).clamp(-1., 1.)
    zeros = torch.zeros_like(change)
    if mode == 0:
        return torch.stack([change, *([zeros]*7)], 2)
    m = margins(z)
    routed = m if mode == 2 else connected(z, x[:, :, 0], x[:, :, 9, :1, :1] > .625, horizon)
    other = rival(routed)
    first = [change, (m/.15).clamp(-1., 1.), (routed/.15).clamp(-1., 1.),
             (other/.15).clamp(-1., 1.)]
    if mode == 3:
        return torch.stack([*first, *([zeros]*4)], 2)
    ink = x[:, :, 0] > 0
    mass = (torch.sigmoid(routed/.019)*ink).sum((-2, -1), keepdim=True)
    quota = mass/ink.sum((-2, -1), keepdim=True).clamp_min(1)
    pressure = ((.96-quota)/.23).clamp(0., 1.)
    negative = x[:, :, 3]*torch.sigmoid(-other/.019)
    return torch.stack([*first, pressure.expand_as(m), rival(pressure*ink),
                        negative, rival(negative)], 2)


class Exchange(ScoreNet):
    """A fixed number of updates with tied parameters and explicit messages."""
    collective = True

    def __init__(self, width=12, prior=2, rounds=2, mode=1, horizon=20,
                 retain=.4, through=False):
        super().__init__(width, False, prior, extra=8)
        self.rounds = int(rounds)
        self.mode = int(mode)
        self.horizon = int(horizon)
        self.retain = float(retain)
        self.through = bool(through)

    def metadata(self):
        return dict(format=4, prior=int(self.prior), rounds=self.rounds, mode=self.mode,
                    horizon=self.horizon, retain=self.retain, through=int(self.through))

    def board(self, x, amp=False):
        b, n, c, h, w = x.shape
        z = origin = .75*x[:, :, 10 if self.prior else 0]
        for k in range(self.rounds):
            prev = z if self.through else z.detach()
            extra = feedback(x, prev, origin, self.mode, self.horizon)
            u = torch.cat([x, extra], 2).flatten(0, 1).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
                new = super().forward(u)
            v = new.float().view(b, n, h, w)
            z = v if k == 0 else self.retain*z+(1.-self.retain)*v
        return z
