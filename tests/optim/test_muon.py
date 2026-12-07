"""Muon runs torch's own step; the buffered paths must not change its state.

``ShardedMuon`` only adds a gather path for DTensors and an optional batched
Newton-Schulz. Everything else is ``torch.optim.Muon``, so a plain-parameter step
has to land on exactly the parameters and momentum torch produces — including
the non-Nesterov case, where the update *is* the momentum buffer and the in-place
normalization inside ``newton_schulz`` would otherwise overwrite it.
"""

import pytest
import torch
from torch import nn

from astrai.optimization.optimizer.muon.sharded_update import ShardedMuon

SHAPES = [(3, 7), (9, 4), (4, 9)]
OPTIONS = dict(
    lr=0.02,
    weight_decay=0.1,
    momentum=0.95,
    ns_steps=5,
    adjust_lr_fn="match_rms_adamw",
)


def test_muon_base_is_torchs_own_class():
    """No in-tree stand-in: the pin guarantees ``torch.optim.Muon`` exists."""
    assert issubclass(ShardedMuon, torch.optim.Muon)


def _pair(buffered: bool, dtype: torch.dtype, **overrides):
    """A reference Muon and a ShardedMuon over identical starting matrices."""
    torch.manual_seed(3407)
    options = {**OPTIONS, **overrides}
    reference = [nn.Parameter(torch.randn(shape, dtype=dtype)) for shape in SHAPES]
    subject = [nn.Parameter(param.detach().clone()) for param in reference]
    return (
        torch.optim.Muon(reference, **options),
        ShardedMuon(subject, reuse_ns_buffers=buffered, **options),
        reference,
        subject,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("buffered", [False, True])
def test_step_matches_torch_optim_muon(dtype, nesterov, buffered):
    reference, subject, wanted, got = _pair(buffered, dtype, nesterov=nesterov)
    for step in range(3):
        generator = torch.Generator().manual_seed(90 + step)
        for full, one in zip(wanted, got):
            gradient = torch.randn(full.shape, generator=generator).to(dtype)
            full.grad = gradient.clone()
            one.grad = gradient.clone()
        reference.step()
        subject.step()
        for full, one in zip(wanted, got):
            # The polynomial is the same; only the buffer layout differs, which
            # can round a bf16 result by one ULP.
            slack = 3e-5 if dtype == torch.float32 else torch.finfo(dtype).eps
            torch.testing.assert_close(one, full, rtol=0, atol=slack)
            # Momentum is the state the next step starts from: exact, no slack.
            torch.testing.assert_close(
                subject.state[one]["momentum_buffer"],
                reference.state[full]["momentum_buffer"],
                rtol=0,
                atol=0,
            )


def test_the_lr_rule_is_torchs():
    """A strategy torch does not know must be rejected by torch's validation."""
    with pytest.raises(ValueError, match="Adjust learning rate"):
        torch.optim.Muon(
            [nn.Parameter(torch.randn(2, 2))], adjust_lr_fn="not_a_strategy"
        )
