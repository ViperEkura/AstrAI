"""Independent references for configurable persistent precision."""

import copy

import torch
from torch import nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from astrai.optimization.optimizer import MuonAdamW
from astrai.optimization.optimizer.precision import PrecisionOptimizer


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
    return MuonAdamW(model, lr=lr, ns_backend="torch", reuse_ns_buffers=True)


def check_precision_storage(
    kind, compute_dtype, master_dtype, stored_dtype, device, offload
):
    torch.manual_seed(42)
    model = make_precision_model(compute_dtype, device)
    reference = copy.deepcopy(model).to(master_dtype).float()
    native = make_precision_optimizer(reference, kind)
    optimizer = PrecisionOptimizer(
        make_precision_optimizer(model, kind),
        cpu_offload=offload,
        master_dtype=master_dtype,
        state_dtype=stored_dtype,
    )
    initial_masters = optimizer.master_state_dict(model.named_parameters())
    for name, parameter in model.named_parameters():
        master = initial_masters[name]
        torch.testing.assert_close(
            parameter, master.to(device=device, dtype=compute_dtype), atol=0, rtol=0
        )
    expected_children = (
        (native.muon, native.adamw) if kind == "muon_adamw" else (native,)
    )
    reference_by_name = dict(reference.named_parameters())
    for step in range(12):
        for (name, p), q in zip(model.named_parameters(), reference.parameters()):
            p.grad = None
            gradient = torch.rand_like(p, dtype=torch.float32) * 0.25
            if name == "norm" and step % 4 == 0:
                gradient = None
            p.main_grad = gradient
            q.grad = gradient
        optimizer.step()
        native.step()
        with torch.no_grad():
            # Native FP32 arithmetic, then independently round only the
            # persistent fields selected by the test's storage policy.
            if master_dtype == torch.bfloat16:
                for q in reference.parameters():
                    q.copy_(q.bfloat16().float())
            if stored_dtype == torch.bfloat16:
                for child in expected_children:
                    for state in child.state.values():
                        for name, value in state.items():
                            if (
                                isinstance(value, torch.Tensor)
                                and value.is_floating_point()
                                and name != "step"
                            ):
                                value.copy_(value.bfloat16().float())
        for p, q in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(p, q.to(compute_dtype), atol=0, rtol=0)
        for name, master in optimizer.master_state_dict(
            model.named_parameters()
        ).items():
            assert master.dtype == master_dtype
            torch.testing.assert_close(
                master.cpu(),
                reference_by_name[name].detach().to(master_dtype).cpu(),
                atol=0,
                rtol=0,
            )
        for child in optimizer._optimizers:
            for state in child.state.values():
                for name, value in state.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        assert value.dtype == (
                            torch.float32 if name == "step" else stored_dtype
                        )
                        if offload:
                            assert value.device.type == "cpu" and value.is_pinned()
        optimizer.zero_grad()
        native.zero_grad()
        if step == 5:
            saved = copy.deepcopy(optimizer.state_dict())
            model = make_precision_model(compute_dtype, device)
            optimizer = PrecisionOptimizer(
                make_precision_optimizer(model, kind),
                cpu_offload=offload,
                master_dtype=master_dtype,
                state_dtype=stored_dtype,
            )
            optimizer.load_state_dict(saved)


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
