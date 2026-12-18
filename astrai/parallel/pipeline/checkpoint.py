"""Unified parallel checkpoint gathering across DP/FSDP2, TP, and PP."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from astrai.optimization.optimizer.precision import _gather_tensor_tree
from astrai.parallel.topology import ParallelTopology

_PP_WRITER_GROUPS: Dict[Tuple[int, ...], Any] = {}


def _get_pp_writer_group(topology: ParallelTopology):
    is_writer = (
        topology.dp_rank == 0 and topology.cp_rank == 0 and topology.tp_rank == 0
    )
    if not is_writer or topology.pp_group is None:
        return None
    ranks = tuple(dist.get_process_group_ranks(topology.pp_group))
    group = _PP_WRITER_GROUPS.get(ranks)
    if group is None:
        group = dist.new_group(
            list(ranks), backend="gloo", use_local_synchronization=True
        )
        _PP_WRITER_GROUPS[ranks] = group
    return group


def gather_pp_checkpoint(
    topology: ParallelTopology,
    weights: Any,
    extras: Dict[str, Any],
    *,
    optimizer: Any,
    pp_boundaries: Optional[List[int]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Gather per-stage weights and optimizer states onto pp_rank == 0."""
    writers = _get_pp_writer_group(topology)
    if writers is None:
        return None, {}
    merged: Dict[str, Any] = {}
    training: Dict[str, Any] = {}
    stages: List[Any] = []
    local = (weights, extras.get("training_model", {}), optimizer.state_dict())
    for source in range(topology.pp_size):
        part = _gather_tensor_tree(local, source, torch.device("cpu"), writers)
        if topology.pp_rank == 0:
            merged.update(part[0])
            training.update(part[1])
            stages.append(part[2])
    payload: Dict[str, Any] = {
        "optimizer": {"pipeline_stages": stages, "boundaries": pp_boundaries}
    }
    if training:
        payload["training_model"] = training
    return (merged if topology.pp_rank == 0 else None), payload
