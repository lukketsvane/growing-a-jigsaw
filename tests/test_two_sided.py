"""Certificate checks independent of the optimizer."""
from dataclasses import replace
import math
import pytest
torch = pytest.importorskip("torch")

from scripts.routes import connected
from scripts.two_sided import certificate, deficits
from scripts.train_routes import BOTH


def test_permutation_and_joint_quota():
    # Drawings retain a 3/4 quota. Only one of the two others
    # claims a majority of an opening. Pad the last mark.
    fields = torch.tensor([[[[.1, .2, .4, -.4], [-.3, .1, -.1, .3]],
                            [[.5, .2, .6, .7], [.8, -.2, .4, .2]],
                            [[.1, -.2, -.3, -.4], [.2, -.4, .5, -.8]]]])
    ink = torch.zeros_like(fields, dtype=torch.bool)
    ink[:, :, 0] = True
    who = torch.tensor([[0, 1, 2, -1]])
    sites = torch.tensor([[[4, 5, 6, 7]]]).expand(1, 4, 4)
    cert, donor, owner = certificate(fields, ink, who, sites, 3, .75)
    torch.testing.assert_close(owner, torch.tensor([[.1, .5, -.3]]))
    torch.testing.assert_close(donor[:, :3], torch.tensor([[.2, -.1, .2]]))
    torch.testing.assert_close(cert, torch.tensor([[.1, -.1, -.3, -torch.inf]]))
    order = torch.tensor([2, 0, 1])
    inverse = order.argsort()
    permuted = torch.where(who >= 0, inverse[who], -1)
    actual = certificate(fields[:, order], ink[:, order], permuted, sites, 3, .75)[0]
    torch.testing.assert_close(actual, cert)


@pytest.mark.parametrize("required", [3, 5])
def test_both_quotas_against_direct_superlevel_counting(required):
    generator = torch.Generator().manual_seed(411)
    source = torch.rand(3, 4, 14, 14, generator=generator)-.78
    scores = torch.randn(source.shape, generator=generator)
    fields = connected(scores, source, torch.zeros_like(source[:, :, :1, :1], dtype=torch.bool), 5)
    who = torch.arange(4)[None, :].expand(3, 4)
    sites = torch.randint(0, 14*14, (3, 4, 6), generator=generator)
    fraction = .65
    cert = certificate(fields, source > 0, who, sites, required, fraction)[0]
    for b in range(3):
        for i in range(4):
            for threshold in (-3., -2., -1., 0., 1., 3., cert[b, i], cert[b, i]-1e-4):
                eligible = fields[b] > threshold
                target = source[b, i] > 0
                keep = (eligible[i] & target).sum() >= math.ceil(float(target.sum())*fraction)
                vote = eligible.flatten(1)[:, sites[b, i]].sum(1)
                vote[i] = 0
                assert (cert[b, i] > threshold) == (keep & (vote.max() >= required))


def test_unreachable_and_empty_strokes_have_finite_gradients():
    for quota in (0, 3):
        x = torch.rand(2, 4, 12, 24, 24)-.5
        scores = torch.randn(2, 4, 24, 24, requires_grad=True)
        owners = torch.randint(-1, 4, (2, quota))
        sites = torch.randint(0, 24*24, (2, quota, 15))
        negative, positive, _ = deficits(scores, x, owners, sites, replace(BOTH, steps=1))
        (negative+positive).backward()
        assert torch.isfinite(scores.grad).all()
        assert torch.isfinite(negative+positive)
