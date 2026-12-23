"""Independent references for precision and Muon optimizer tests."""

import torch
from torch import nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from astrai.optimization.optimizer import OptimizerFactory


def make_precision_model(dtype, device):
    model = nn.Module()
    model.matrix = nn.Parameter(torch.full((8, 8), 0.02, dtype=dtype, device=device))
    model.norm = nn.Parameter(torch.ones(8, dtype=dtype, device=device))
    return model


def make_precision_optimizer(model, kind, *, lr: float = 1e-3):
    if kind == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=0.1
        )
    if kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, fused=True)
    return OptimizerFactory.create(
        "muon_adamw", model, lr=lr, ns_backend="torch", reuse_ns_buffers=True
    )


def assert_precision_state(actual, expected, *, rtol=0, atol=0):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for name in actual:
            assert_precision_state(actual[name], expected[name], rtol=rtol, atol=atol)
    elif isinstance(actual, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_precision_state(left, right, rtol=rtol, atol=atol)
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=rtol, atol=atol)
    else:
        assert actual == expected


def reference_muon_step(params, state, *, nesterov, **options):
    """Exact Muon step that preserves raw EMA momentum even for BF16 non-Nesterov."""
    lr = options["lr"]
    weight_decay = options["weight_decay"]
    momentum = options["momentum"]
    ns_coefficients = options.get("ns_coefficients", (3.4445, -4.775, 2.0315))
    ns_steps = options["ns_steps"]
    eps = options.get("eps", 1e-7)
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
