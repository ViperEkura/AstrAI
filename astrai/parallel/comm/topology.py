"""Trainer rank layout and per-dimension communication groups.

The mesh is (pp, dp, cp, tp), ordered from slowest/outermost to
fastest/innermost so bandwidth-intensive TP stays on contiguous intra-node
NVLink ranks, followed by CP, DP, and PP. Keeping DP and CP adjacent allows
flattening ``("dp", "cp")`` into a single contiguous ``dp_cp`` sub-mesh for
FSDP2 / ``replicate`` gradient reduction across all 4D combinations.
"""

import logging
from typing import Dict, Optional, Tuple

import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

logger = logging.getLogger(__name__)

# Meshes cached per (world, pp, dp, cp, tp, device) so repeated topology builds
# in one process never duplicate process-group creation.
_MESH_CACHE: Dict[Tuple[int, int, int, int, int, str], DeviceMesh] = {}


class ParallelTopology:
    """Rank layout for ``world_size = pp_size * dp_size * cp_size * tp_size``.

    Attributes:
        pp_size / dp_size / cp_size / tp_size: decomposition of the world.
        dp_cp_size: combined data + context parallel group size (``dp_size * cp_size``).
        global_rank: rank in the WORLD group.
        pp_rank / dp_rank / cp_rank / tp_rank: positions inside each group.
        dp_group / pp_group / cp_group / tp_group / dp_cp_group: one subgroup
            per dimension. All are real groups whenever a mesh exists — a
            singleton where the dimension is inactive — and all are ``None``
            on a trivial layout (no mesh, the world group plays every role).
        dp_cp_mesh: contiguous 1-D ``DeviceMesh`` flattened over ``("dp", "cp")``
            for FSDP2 / ``replicate`` sharding and gradient reduction.
        cp_mesh: 1-D ``DeviceMesh`` over the cp dimension.
        tp_mesh: 1-D ``DeviceMesh`` over the tp dimension.
    """

    def __init__(
        self,
        world_size: int,
        cp_size: int = 1,
        tp_size: int = 1,
        device_type: str = "cuda",
        pp_size: int = 1,
    ):
        if tp_size < 1 or cp_size < 1:
            raise ValueError(
                f"cp_size and tp_size must be >= 1, got cp={cp_size} tp={tp_size}"
            )
        if pp_size < 1 or world_size % (cp_size * tp_size * pp_size) != 0:
            raise ValueError(
                f"world_size ({world_size}) must be divisible by "
                f"cp_size * tp_size * pp_size ({cp_size * tp_size * pp_size})"
            )
        self.world_size = world_size
        self.cp_size = cp_size
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.dp_size = world_size // (cp_size * tp_size * pp_size)
        self.dp_cp_size = self.dp_size * cp_size
        self.device_type = device_type

        self.global_rank = dist.get_rank() if dist.is_initialized() else 0
        self.tp_rank = self.global_rank % tp_size
        self.cp_rank = (self.global_rank // tp_size) % cp_size
        self.dp_rank = (self.global_rank // (cp_size * tp_size)) % self.dp_size
        self.pp_rank = self.global_rank // (self.dp_size * cp_size * tp_size)
        self.dp_cp_rank = self.dp_rank * cp_size + self.cp_rank

        self.mesh: Optional[DeviceMesh] = None
        self._dp_cp_mesh: Optional[DeviceMesh] = None
        self.dp_group = None
        self.pp_group = None
        self.cp_group = None
        self.tp_group = None
        self.dp_cp_group = None

        # Only materialize a mesh when a parallel dimension is active — the
        # trivial path creates no groups and stays byte-identical to legacy.
        if (
            world_size > 1
            and dist.is_initialized()
            and (cp_size > 1 or tp_size > 1 or pp_size > 1)
        ):
            key = (world_size, pp_size, self.dp_size, cp_size, tp_size, device_type)
            mesh = _MESH_CACHE.get(key)
            if mesh is None:
                mesh = init_device_mesh(
                    device_type,
                    (pp_size, self.dp_size, cp_size, tp_size),
                    mesh_dim_names=("pp", "dp", "cp", "tp"),
                )
                _MESH_CACHE[key] = mesh
            self.mesh = mesh
            # Flatten contiguous ("dp", "cp") once so FSDP2 / replicate can
            # reduce gradients across all replicas and context-parallel slices
            # of the same PP stage and TP shard.
            self._dp_cp_mesh = mesh[("dp", "cp")]._flatten("dp_cp")
            # Every dimension carries a group once a mesh exists — a
            # singleton where the dimension is inactive. Consumers can
            # reduce on their own dimension unconditionally, with no
            # world-group fallback that could leak across dimensions.
            self.dp_group = mesh.get_group("dp")
            self.pp_group = mesh.get_group("pp")
            self.cp_group = mesh.get_group("cp")
            self.tp_group = mesh.get_group("tp")
            self.dp_cp_group = self._dp_cp_mesh.get_group()

            logger.info(
                "parallel topology: world=%d pp=%d dp=%d cp=%d tp=%d "
                "(rank %d -> pp=%d dp=%d cp=%d tp=%d)",
                world_size,
                pp_size,
                self.dp_size,
                cp_size,
                tp_size,
                self.global_rank,
                self.pp_rank,
                self.dp_rank,
                self.cp_rank,
                self.tp_rank,
            )

    @property
    def dp_mesh(self) -> Optional[DeviceMesh]:
        """1-D ``DeviceMesh`` over the dp dimension, or ``None`` when no mesh exists."""
        return self.mesh["dp"] if self.mesh is not None else None

    @property
    def dp_cp_mesh(self) -> Optional[DeviceMesh]:
        """1-D flattened ``DeviceMesh`` over ``("dp", "cp")``, or ``None`` on trivial layouts."""
        return self._dp_cp_mesh

    @property
    def pp_mesh(self) -> Optional[DeviceMesh]:
        """1-D ``DeviceMesh`` over the pp dimension, or ``None`` when no mesh exists."""
        return self.mesh["pp"] if self.mesh is not None else None

    @property
    def cp_mesh(self) -> Optional[DeviceMesh]:
        """1-D ``DeviceMesh`` over the cp dimension, consumed by the
        experimental ``context_parallel`` API.  ``None`` when the dimension
        is inactive (no mesh) — :class:`astrai.parallel.runtime.cp.CPState` gates
        on this."""
        return self.mesh["cp"] if self.mesh is not None else None

    @property
    def tp_mesh(self) -> Optional[DeviceMesh]:
        """1-D ``DeviceMesh`` over the tp dimension, or ``None`` when no mesh exists."""
        return self.mesh["tp"] if self.mesh is not None else None

    @property
    def is_trivial(self) -> bool:
        return self.cp_size == 1 and self.tp_size == 1 and self.pp_size == 1

    @property
    def is_global_writer(self) -> bool:
        """Whether this rank is the unique global checkpoint writer (0, 0, 0, 0)."""
        return (
            self.pp_rank == 0
            and self.dp_rank == 0
            and self.cp_rank == 0
            and self.tp_rank == 0
        )

    def is_dp_leader(self) -> bool:
        """Whether this rank leads its dp group (pp_rank == cp_rank == tp_rank == 0).

        Ranks with the same dp_rank consume the same batch: cp peers hold
        different sequence slices of it, tp peers identical copies.
        """
        return self.cp_rank == 0 and self.tp_rank == 0 and self.pp_rank == 0

    def samples_per_replica(self, dataset_len: int) -> int:
        """Dataset length as one dp replica sees it (ceil over ``dp_size``).

        Matches ``RDSampler``'s no-drop-last sharding, so callers can derive
        per-replica epoch/step counts consistently with the sampler.
        """
        return (dataset_len + self.dp_size - 1) // self.dp_size

    def reduce_sum(self, values: Tensor) -> Tensor:
        """Sum ``values`` across the dp dimension; single-process no-op.

        The reduce runs on the dp group (the world group on a trivial
        layout).  cp peers are deliberately excluded: they hold values
        derived from the same batch, and summing them in would
        double-count.
        """
        if self.dp_size <= 1 or not dist.is_initialized():
            return values
        dist.all_reduce(values, op=dist.ReduceOp.SUM, group=self.dp_group)
        return values

    def reduce_sum_dp_cp(self, values: Tensor) -> Tensor:
        """Sum ``values`` across the combined ``dp * cp`` domain; single-process no-op."""
        if self.dp_cp_size <= 1 or not dist.is_initialized():
            return values
        dist.all_reduce(values, op=dist.ReduceOp.SUM, group=self.dp_cp_group)
        return values

    def reduce_mean(self, values: Tensor) -> Tensor:
        """Average ``values`` across the dp dimension; single-process no-op."""
        if self.dp_size <= 1 or not dist.is_initialized():
            return values
        return self.reduce_sum(values) / self.dp_size


def build_topology(
    cp_size: int = 1, tp_size: int = 1, device_type: str = "cuda", pp_size: int = 1
) -> ParallelTopology:
    """Build the topology for the current process group.

    Requires the WORLD group to be initialized when any dimension is active.
    """
    world = dist.get_world_size() if dist.is_initialized() else 1
    if (cp_size > 1 or tp_size > 1 or pp_size > 1) and not dist.is_initialized():
        raise RuntimeError(
            "context/tensor parallelism requires an initialized process "
            "group; run inside setup_parallel/spawn_parallel_fn"
        )
    return ParallelTopology(world, cp_size, tp_size, device_type, pp_size)
