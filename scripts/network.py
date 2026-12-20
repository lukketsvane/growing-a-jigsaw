"""A shared scorer trained from positive shapes and unassigned negative strokes."""

import io
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# A view uses millimetres divided by nominal piece pitch. No glyph-specific
# dimensions or set ordering enter the scorer.
TAU = 0.030


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.SiLU())


class ScoreNet(nn.Module):
    def __init__(self, width=12, blind=False, prior=False, extra=0):
        super().__init__()
        w = width
        self.width = w
        self.blind = blind
        self.prior = prior
        self.local = conv((12 if prior else 10) + extra, w)
        self.halfway = conv(w, w, 2)
        self.context = nn.Sequential(conv(w, 2 * w, 2), conv(2 * w, 2 * w), conv(2 * w, 2 * w))
        self.mix = conv(3 * w, w)
        self.fine = conv(2 * w, w)
        self.residual = nn.Conv2d(w, 1, kernel_size=1)
        nn.init.zeros_(self.residual.bias)
        nn.init.normal_(self.residual.weight, std=0.028)

    def forward(self, x):
        if self.blind:
            x = x.clone()
            x[:, [3, 6]] = 0
        a = self.local(x)
        b = self.halfway(a)
        c = self.context(b)
        d = self.mix(torch.cat([b, F.interpolate(c, scale_factor=2)], 1))
        e = self.fine(torch.cat([a, F.interpolate(d, scale_factor=2)], 1))
        return 0.75 * x[:, 10 if self.prior else 0] + 0.48 * self.residual(e).squeeze(1).tanh()


def save_checked(path, content):
    """Checkpoint in memory first, then verify the bytes on both sides of rename."""
    destination = Path(path)
    for attempt in range(13):
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, delete=False, prefix=destination.stem + "-", suffix=".part"
            ) as f:
                temp = Path(f.name)
                f.write(content)
            if temp.read_bytes() != content:
                raise OSError("Temporary checkpoint truncated")
            os.replace(temp, destination)
            if destination.read_bytes() != content:
                raise OSError("Final checkpoint truncated")
            return
        except OSError as exc:
            # A streamed or removable drive can stall temporarily. Keep the
            # in-memory checkpoint alive while the mount recovers.
            if attempt == 12 or (attempt >= 5 and exc.errno not in (28, 122)):
                raise
            delay = min(60, 2**attempt)
            print(
                f"Waiting {delay}s for checkpoint storage ({destination.name}, error {exc.errno})",
                flush=True,
            )
            time.sleep(delay)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def export(net, path):
    layers = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    data = {"format": 1, "blind": int(net.blind), "width": net.width}
    if net.prior:
        data["format"] = 1 + int(net.prior)
    if getattr(net, "collective", False):
        data.update(net.metadata())
    for i, layer in enumerate(layers):
        data[f"w{i}"] = layer.weight.detach().cpu().numpy()
        data[f"b{i}"] = layer.bias.detach().cpu().numpy()
    archive = io.BytesIO()
    np.savez(archive, **data)
    save_checked(path, archive.getvalue())


def from_numpy(path):
    with np.load(path, allow_pickle=False) as z:
        if int(z["format"]) == 5:
            from scripts.confluence import Confluence

            net = Confluence(
                **{key: z[key].item() for key in ("width", "prior", "mode", "horizon", "toll")}
            )
        elif int(z["format"]) == 4:
            from scripts.exchange import Exchange

            net = Exchange(
                **{
                    key: z[key].item()
                    for key in ("width", "prior", "rounds", "mode", "horizon", "retain", "through")
                }
            )
        else:
            net = ScoreNet(int(z["width"]), bool(z["blind"]), int(z["format"]) - 1)
        layers = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
        with torch.no_grad():
            for i, layer in enumerate(layers):
                layer.weight.copy_(torch.from_numpy(z[f"w{i}"]))
                layer.bias.copy_(torch.from_numpy(z[f"b{i}"]))
    return net


def stroke_logits(scores, owners, sites):
    """Gather just the rows used by the set event, in B x M x K x N order."""
    b, n, _, _ = scores.shape
    samples = torch.gather(scores.flatten(2), 2, sites.flatten(1)[:, None].expand(-1, n, -1))
    data = samples.reshape(b, n, *sites.shape[1:]).permute(0, 2, 3, 1)
    ids = torch.arange(n, device=data.device)
    return data, owners[:, :, None] == ids, owners >= 0


def stroke_loss(logits, owners, sites, method):
    """Marginalize the unknown donor. The named owner is the only forbidden label."""
    a, forbid, mask = stroke_logits(logits, owners, sites)
    # Padded records have a negative owner and contribute zero.
    log_p = a.log_softmax(-1)
    if method == "apart":
        ll = log_p.masked_fill(forbid.unsqueeze(2), -1e4).logsumexp(-1).mean(-1)
    elif method == "nearest":
        # A hard latent assignment on the current scores, no marginalization.
        ll = log_p.mean(2).masked_fill(forbid, -1e4).amax(-1)
    elif method == "joint":
        ll = log_p.sum(2).masked_fill(forbid, -1e4).logsumexp(-1) / a.shape[2]
    else:
        raise ValueError(method)
    return -(ll * mask).sum() / mask.sum().clamp(min=1)


def objectives(scores, x, owners, sites, method="joint", tau=TAU):
    """IoU, positive fragments, negative strokes, locality and material cost."""
    target = (x[:, :, 0] > 0).float()
    logits = scores / tau
    logp = logits.log_softmax(1)
    p = logp.exp()
    intersect = (p * target).sum((2, 3))
    union = (p + target).sum((2, 3)) - intersect
    fit = 1.0 - (intersect / union.clamp(min=1)).mean()
    positive = -(logp * target).sum() / target.sum().clamp(min=1)
    negative = stroke_loss(logits, owners, sites, method)
    distance = (-0.75 * x[:, :, 0]).clamp(min=0.0)
    reach = (p * distance.square()).sum(1).mean()
    # A thin protrusion loses membership after erosion and regrowth.
    eroded = -F.max_pool2d(-p, 5, 1, 2)
    opened = F.max_pool2d(eroded, 5, 1, 2)
    thin = (p - opened).sum(1).mean()
    tv = (p[..., 1:] - p[..., :-1]).abs().sum(1).mean() + (p[:, :, 1:] - p[:, :, :-1]).abs().sum(
        1
    ).mean()
    return torch.stack([fit, positive, negative, reach, thin, tv])
