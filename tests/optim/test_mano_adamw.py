import math
from copy import deepcopy

import pytest
import torch
from torch import nn

from astrai.model import AutoRegressiveLM
from astrai.model.components.linear import Linear
from astrai.optimization.optimizer import CompositeOptimizer, Mano, OptimizerFactory
from tests.support.models import make_tiny_config


def test_mano_one_step_projects_to_tangent_space():
    original = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    param = torch.nn.Parameter(original.clone())
    grad = torch.tensor([[4.0, -3.0], [1.0, 1.0]])
    param.grad = grad.clone()

    optimizer = Mano(
        [param], lr=0.1, momentum=0.0, nesterov=False, eps=1e-8, weight_decay=0.0
    )
    optimizer.step()

    dim = 0
    tangent = grad - (torch.sum(grad * original, dim=dim, keepdim=True) * original)
    direction = tangent / (torch.norm(tangent, p=2, dim=dim, keepdim=True) + 1e-8)
    adjusted_lr = 0.1 * 0.2 * math.sqrt(direction.shape[dim])
    expected = original - adjusted_lr * direction
    torch.testing.assert_close(param, expected)


def test_mano_alternates_projection_axis():
    """Step 0 projects along dim 0, step 1 along dim 1 (steps % 2)."""
    original = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    param = torch.nn.Parameter(original.clone())
    eps = 1e-8
    optimizer = Mano(
        [param], lr=0.1, momentum=0.0, nesterov=False, eps=eps, weight_decay=0.0
    )

    param.grad = torch.ones(2, 2)
    optimizer.step()
    after_step0 = param.detach().clone()

    param.grad = torch.ones(2, 2)
    optimizer.step()

    grad = torch.ones(2, 2)

    def projected(after, dim):
        tangent = grad - (torch.sum(grad * after, dim=dim, keepdim=True) * after)
        direction = tangent / (torch.norm(tangent, p=2, dim=dim, keepdim=True) + eps)
        adjusted_lr = 0.1 * 0.2 * math.sqrt(direction.shape[dim])
        return after - adjusted_lr * direction

    torch.testing.assert_close(param.detach(), projected(after_step0, dim=1))
    # The dim=1 result is distinct, so the assertion above pins the axis.
    assert not torch.allclose(param.detach(), projected(after_step0, dim=0))


def test_mano_rejects_non_2d_parameters():
    param = torch.nn.Parameter(torch.randn(3, 4, 5))
    with pytest.raises(ValueError, match="2D"):
        Mano([param])


@pytest.mark.parametrize(
    "matrix,scalar", [("mano", "nadamw"), ("nora", "adamw"), ("muon", "nadamw")]
)
def test_composite_optimizer_from_model_pairs_any_matrix_and_scalar(matrix, scalar):
    model = AutoRegressiveLM(make_tiny_config())
    opt = OptimizerFactory.create(
        "composite",
        model,
        matrix=matrix,
        scalar=scalar,
        lr=1e-3,
        weight_decay=0.05,
    )
    assert isinstance(opt, CompositeOptimizer)
    assert opt.optimizer_name == f"{matrix}_{scalar}"
    assert set(opt.state_dict()) == {matrix, scalar}

    loss = model(torch.randint(0, 64, (2, 4)))["logits"].square().mean()
    loss.backward()
    opt.step()

    saved = deepcopy(opt.state_dict())
    opt2 = CompositeOptimizer.from_model(
        AutoRegressiveLM(make_tiny_config()),
        matrix=matrix,
        scalar=scalar,
        lr=1e-3,
        weight_decay=0.05,
    )
    opt2.load_state_dict(saved)
    assert set(opt2.state_dict()) == {matrix, scalar}


@pytest.mark.parametrize(
    ("preset", "matrix_name", "scalar_name"),
    [
        ("muon_adamw", "muon", "adamw"),
        ("mano_adamw", "mano", "adamw"),
        ("nora_nadamw", "nora", "nadamw"),
    ],
)
def test_composite_presets_handle_single_slot_modules(preset, matrix_name, scalar_name):
    """Modules with only matrix or only scalar weights (e.g. PP stages) work cleanly."""
    matrix_only = Linear(4, 4, bias=False)
    opt_matrix = OptimizerFactory.create(preset, matrix_only, lr=1e-3)
    assert isinstance(opt_matrix, CompositeOptimizer)
    assert opt_matrix.active_sub_optimizer_names == (matrix_name,)
    matrix_only.weight.grad = torch.ones_like(matrix_only.weight)
    opt_matrix.step()

    scalar_only = nn.LayerNorm(4)
    opt_scalar = OptimizerFactory.create(preset, scalar_only, lr=1e-3)
    assert isinstance(opt_scalar, CompositeOptimizer)
    assert opt_scalar.active_sub_optimizer_names == (scalar_name,)
    for param in scalar_only.parameters():
        param.grad = torch.ones_like(param)
    opt_scalar.step()
