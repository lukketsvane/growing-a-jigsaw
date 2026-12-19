"""A differentiable surrogate for resistance to a coordinated translation.

Contact flux is a local approximation, while the path and cut calculation
on its directed graph is exact. Independently test the final polygons with
seams.slide, which uses neither raster gradients nor a discrete angle grid.
"""
import math
import torch
import torch.nn.functional as F


def closure(a):
    """All-pairs maximum bottleneck values. Diagonal is infinite."""
    n = a.shape[-1]
    eye = torch.eye(n, device=a.device, dtype=torch.bool)
    reach = a.masked_fill(eye, torch.inf)
    # The self edges admit paths shorter than the power of two.
    # Use max(dim) for a single subgradient through each selected path.
    for _ in range((n-2).bit_length()):
        reach = torch.minimum(reach.unsqueeze(-1), reach.unsqueeze(-3)).max(-2).values
    return reach


def contacts(p, angles, ratio=.50, smooth=3):
    """Estimate approach in excess of kerf / travel, integrated along seams.

    Every term compares i on one side of the interface with the inward
    gradient of j on the other. The reverse term restores reciprocity. At
    opposite angles the matrices transpose. Only half a circle is needed.
    """
    b, n, h, w = p.shape
    if smooth > 1:
        k = smooth//2
        p = F.avg_pool2d(F.pad(p, (k,)*4, mode="replicate"), smooth, 1)
    q = F.pad(p, (1,)*4, mode="replicate")
    dx = (q[:, :, 1:-1, 2:]-q[:, :, 1:-1, :-2])*.5
    dy = (q[:, :, 2:, 1:-1]-q[:, :, :-2, 1:-1])*.5
    dx = dx.reshape(b, 1, n, -1)
    dy = dy.reshape(b, 1, n, -1)
    bearing = angles.reshape(1, -1, 1, 1)
    rate = dx*torch.cos(bearing)+dy*torch.sin(bearing)
    clearance = ratio*torch.sqrt(dx.square()+dy.square()+1.e-10)
    mask = p.flatten(2)
    def integrate(differential):
        values = torch.bmm(mask, differential.flatten(1, 2).transpose(1, 2))
        return values.reshape(b, n, -1, n).transpose(1, 2)
    approach = integrate(F.relu(rate-clearance))
    away = integrate(F.relu(-rate-clearance))
    a = approach+away.transpose(-1, -2)
    return a.masked_fill(torch.eye(n, device=a.device, dtype=torch.bool), 0.)


def movement(scores, maps, spec, offset):
    """Pool pixel-level evidence into a directed cut at each orientation."""
    z = scores
    if spec.contact == "support":
        # The rooted margin field can miss remote regions. Clamp it before
        # mixing in local evidence. This is a training surrogate only.
        z = .25*scores+.75*maps.clamp(-.4, .4)
    p = (z/spec.softness).softmax(1)
    angles = (torch.arange(spec.bearings, device=p.device)+offset)*math.pi/spec.bearings
    graph = contacts(p, angles, spec.ratio, spec.smooth)
    if spec.contact == "local":
        forward = graph.amax(-1)
        backward = graph.amax(-2)
        paths = torch.cat([forward, backward], -1)
    else:
        paths = closure(graph).flatten(-2)
    miss = F.softplus((spec.cut-paths)*(3./spec.cut))/3.
    return .6*miss.mean()+.4*miss.amax(-1).mean()
