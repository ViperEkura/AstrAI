"""Muon updates must preserve raw EMA momentum across all dtypes and paths.

``ShardedMuon`` wraps ``torch.optim.Muon`` with DTensor gathers, optional
buffered/batched Newton-Schulz, and a BF16 non-Nesterov copy guard. In
PyTorch 2.13, ``torch.optim._muon._zeropower_via_newtonschulz`` normalizes a
BF16 input in place, which aliases and overwrites ``momentum_buffer`` when
``nesterov=False``. ``ShardedMuon`` always clones before orthogonalization in
that case so the raw EMA momentum is preserved across standard, buffered, and
sharded paths alike.
"""

import pytest
import torch
from torch import nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from astrai.optimization.optimizer.muon.sharded_update import ShardedMuon

SHAPES = [(3, 7), (9, 4), (4, 9)]
OPTIONS = dict(
    lr=0.02,
    weight_decay=0.1,
    momentum=0.95,
    ns_coefficients=(3.4445, -4.775, 2.0315),
    ns_steps=5,
    eps=1e-7,
    adjust_lr_fn="match_rms_adamw",
)


def _reference_muon_step(params, state, *, nesterov, **options):
    """Exact Muon step that preserves raw EMA momentum even for BF16 non-Nesterov."""
    lr = options["lr"]
    weight_decay = options["weight_decay"]
    momentum = options["momentum"]
    ns_coefficients = options["ns_coefficients"]
    ns_steps = options["ns_steps"]
    eps = options["eps"]
    adjust_lr_fn = options["adjust_lr_fn"]
    with torch.no_grad():
        for param in params:
            grad = param.grad
            buf = state.setdefault(param, {}).setdefault(
                "momentum_buffer", torch.zeros_like(grad)
            )
            buf.lerp_(grad, 1 - momentum)
            update = grad.lerp(buf, momentum) if nesterov else buf.clone()
            ortho = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)
            adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
            param.mul_(1 - lr * weight_decay)
            param.add_(ortho, alpha=-adjusted_lr)


def test_muon_base_is_torchs_own_class():
    """No in-tree stand-in: the pin guarantees ``torch.optim.Muon`` exists."""
    assert issubclass(ShardedMuon, torch.optim.Muon)


def _pair(buffered: bool, dtype: torch.dtype, **overrides):
    """Reference parameters and a ShardedMuon over identical starting matrices."""
    torch.manual_seed(3407)
    options = {**OPTIONS, **overrides}
    reference = [nn.Parameter(torch.randn(shape, dtype=dtype)) for shape in SHAPES]
    subject = [nn.Parameter(param.detach().clone()) for param in reference]
    torch_opt = (
        torch.optim.Muon(reference, **options)
        if dtype != torch.bfloat16 or options.get("nesterov", True)
        else None
    )
    return (
        torch_opt,
        ShardedMuon(subject, reuse_ns_buffers=buffered, **options),
        reference,
        subject,
        options,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("buffered", [False, True])
def test_step_matches_reference_muon_and_preserves_momentum(dtype, nesterov, buffered):
    torch_opt, subject, wanted, got, options = _pair(buffered, dtype, nesterov=nesterov)
    ref_state = {}
    for step in range(3):
        generator = torch.Generator().manual_seed(90 + step)
        for full, one in zip(wanted, got):
            gradient = torch.randn(full.shape, generator=generator).to(dtype)
            full.grad = gradient.clone()
            one.grad = gradient.clone()
        if torch_opt is not None:
            torch_opt.step()
            expected_state = torch_opt.state
        else:
            _reference_muon_step(wanted, ref_state, **options)
            expected_state = ref_state
        subject.step()
        for full, one in zip(wanted, got):
            # The polynomial is the same; only the buffer layout differs, which
            # can round a bf16 result by one ULP.
            slack = 3e-5 if dtype == torch.float32 else torch.finfo(dtype).eps
            torch.testing.assert_close(one, full, rtol=0, atol=slack)
            # Momentum is the state the next step starts from: exact, no slack.
            torch.testing.assert_close(
                subject.state[one]["momentum_buffer"],
                expected_state[full]["momentum_buffer"],
                rtol=0,
                atol=0,
            )


def test_bf16_non_nesterov_keeps_gradient_scale_in_momentum():
    """Momentum must not be unit-normalized in place when dtype=bf16, nesterov=False."""
    for buffered in (False, True):
        param = nn.Parameter(torch.randn(4, 6, dtype=torch.bfloat16))
        opt = ShardedMuon(
            [param],
            lr=0.02,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=False,
            reuse_ns_buffers=buffered,
        )
        param.grad = torch.full((4, 6), 1e-2, dtype=torch.bfloat16)
        opt.step()
        expected = torch.zeros_like(param.grad).lerp(param.grad, 1 - 0.95)
        buf = opt.state[param]["momentum_buffer"]
        torch.testing.assert_close(buf, expected, rtol=0, atol=0)
        assert buf.float().norm().item() < 0.1


def test_the_lr_rule_is_torchs():
    """A strategy torch does not know must be rejected by torch's validation."""
    with pytest.raises(ValueError, match="Adjust learning rate"):
        torch.optim.Muon(
            [nn.Parameter(torch.randn(2, 2))], adjust_lr_fn="not_a_strategy"
        )
