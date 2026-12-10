"""Training optimizers: standalone algorithms, parameter partitioning, and composition."""

from astrai.optimization.optimizer.composite import (
    MATRIX_OPTIMIZERS,
    SCALAR_OPTIMIZERS,
    CompositeOptimizer,
    ManoAdamW,
    MuonAdamW,
    NoraNAdamW,
    composite_state_dict,
    composite_step,
    composite_zero_grad,
    refresh_param_groups,
)
from astrai.optimization.optimizer.factory import OptimizerFactory
from astrai.optimization.optimizer.mano import Mano
from astrai.optimization.optimizer.muon import ShardedMuon
from astrai.optimization.optimizer.nadamw import NAdamW
from astrai.optimization.optimizer.nora import Nora, nora_direction, nora_lr_scale
from astrai.optimization.optimizer.partition import (
    ParameterGroups,
    partition_parameters,
)

__all__ = [
    "CompositeOptimizer",
    "MATRIX_OPTIMIZERS",
    "Mano",
    "ManoAdamW",
    "MuonAdamW",
    "NAdamW",
    "Nora",
    "NoraNAdamW",
    "OptimizerFactory",
    "ParameterGroups",
    "SCALAR_OPTIMIZERS",
    "ShardedMuon",
    "composite_state_dict",
    "composite_step",
    "composite_zero_grad",
    "nora_direction",
    "nora_lr_scale",
    "partition_parameters",
    "refresh_param_groups",
]
