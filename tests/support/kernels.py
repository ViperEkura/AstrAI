"""Shared numerical error metrics for CUDA kernel verification tests."""

import torch
import torch.nn.functional as F


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def cosine_similarity(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return F.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    ).item()
