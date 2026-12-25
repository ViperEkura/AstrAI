"""Context (sequence) parallelism primitives — universal, executor-free.

Splits the *sequence* dimension across a cp group.  Everything except
attention is per-token and runs on plain local tensors; the experimental
``torch.distributed.tensor.experimental.context_parallel`` context manager
(1) shards the caller's batch buffers in place along their sequence dims
(contiguous chunks; the head-tail load balancer stays disabled) and
(2) patches ``F.scaled_dot_product_attention`` so the SDPA call inside the
model becomes ring attention over the cp group.  The patch accepts plain
``[B, H, S, D]`` q/k/v, so no model code sees a DTensor.

Loss normalization: each rank computes ``cross_entropy(..., reduction="sum")``
over its local (load-balanced) slice.  ``mean_loss`` turns that into the
true global mean via one (sum, count) all-reduce, and ``scaled_loss`` scales
it by ``cp_size`` — data-parallel gradient reducers (DDP / FSDP) average over
groups that contain all cp peers, so without the factor the averaged
gradient would be ``1/cp`` of the single-device value.

Strategy composition: :meth:`CPState.evaluate_token_mean` runs any strategy that
implements the token-mean two-phase protocol (:class:`TokenMeanStrategy`)
— the strategy runs its normal forward/reduction code on whatever
sequence it is handed, and the decorator owns the shard entry and the
loss rescale.  Strategies never grow a CP twin method.
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Dict, List, Protocol, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor.experimental import context_parallel
from torch.nn.attention import SDPBackend, sdpa_kernel

from astrai.extension.runtime import snapshot_op_selection
from astrai.parallel.comm.topology import ParallelTopology

try:  # private torch module — torch may move or rename it between versions
    from torch.distributed.tensor.experimental._context_parallel._attention import (
        _cp_options,
    )
except ImportError:  # pragma: no cover - load balancing then stays default
    _cp_options = None

logger = logging.getLogger(__name__)


class LossReduction(Enum):
    """How a training loss reduces over the batch.

    The declared reduction decides context-parallel compatibility:
    TOKEN_MEAN losses shard freely (each rank sums its own tokens), while
    SEQUENCE losses need cross-shard protocols that do not exist yet —
    logprob shifts that straddle shard boundaries and per-sequence
    reductions would need cp-group all-reduces.
    """

    TOKEN_MEAN = auto()
    SEQUENCE = auto()


@dataclass
class TokenLoss:
    """Local token-level reduction — the CP-compatible loss currency.

    ``loss_sum`` carries grad; ``token_count`` is the number of tokens
    that contributed.  ``mean()`` is what a single-process run would
    backward; under CP the counts (and, for reporting, the sums) are
    group-wide.
    """

    loss_sum: Tensor
    token_count: Tensor

    def mean(self) -> Tensor:
        return self.loss_sum / self.token_count.clamp(min=1.0)


class TokenMeanStrategy(Protocol):
    """The strategy contract :meth:`CPState.evaluate_token_mean` composes with.

    Mirrors the token-mean phase methods of ``_CEStrategy`` (astrai.trainer.strategy.supervised)
    so this layer stays trainer-import free.  The forward/output types are
    opaque to the decorator and typed ``Any`` here; concretely they are
    the strategy's forward-result and loss-output dataclasses.
    """

    loss_reduction: LossReduction

    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]: ...

    def shard_spec(
        self, batch: Dict[str, Tensor]
    ) -> Tuple[List[Tensor], List[int]]: ...

    def forward_tokens(self, batch: Dict[str, Tensor]) -> Any: ...

    def reduce_loss(self, forward: Any, batch: Dict[str, Tensor]) -> TokenLoss: ...

    def token_loss_output(
        self, loss: Tensor, reported_loss: Tensor, forward: Any
    ) -> Any: ...


def _sdpa_is_native() -> bool:
    """Whether the active attention implementation routes through torch SDPA.

    Ring attention hooks ``F.scaled_dot_product_attention`` only; the CUDA
    paged kernels and FlashAttention never see the patch.  Fail loudly per
    the repo's no-silent-fallback convention.
    """
    return snapshot_op_selection().choice("attention")[0] in ("torch", "torch_native")


class CPState:
    """Per-run context-parallel coordinator.

    Held by whoever drives the forward pass (a strategy today, the serving
    runtime later); knows only the topology, never an executor.
    """

    def __init__(self, topology: ParallelTopology, *, load_balance: bool = False):
        if topology.cp_size <= 1 or topology.cp_mesh is None:
            raise ValueError(
                f"CPState requires an active cp dimension, got cp_size="
                f"{topology.cp_size}"
            )
        self.topology = topology
        self.load_balance = bool(load_balance)
        self._configure_load_balance(self.load_balance)

    @staticmethod
    def _configure_load_balance(enabled: bool) -> None:
        """Configure PyTorch's head-tail sequence load balancer for ring attention.

        Defaults to ``False`` (contiguous chunks) for compatibility with torch
        2.11 where the balanced path mis-merged partial LSEs. On torch 2.13+,
        setting ``cp.load_balance=True`` balances causal attention FLOPs across
        CP ranks.
        """
        if _cp_options is not None:
            _cp_options.enable_load_balance = enabled

    @property
    def size(self) -> int:
        return self.topology.cp_size

    @property
    def rank(self) -> int:
        return self.topology.cp_rank

    @contextmanager
    def shard(self, buffers: List[Tensor], seq_dims: Sequence[int]):
        """Shard ``buffers`` in place across the cp group inside the context.

        Buffers are mutated to the rank's local sequence slice (contiguous;
        see :meth:`CPState._disable_load_balance`) and not restored on exit.
        All buffers in one call share the same rearrangement, so
        position-aligned tensors (inputs, targets, positions) stay aligned.
        """
        if not _sdpa_is_native():
            raise RuntimeError(
                "context parallelism requires the Torch attention "
                "implementation (SDPA); the active choice bypasses the ring hook"
            )

        # The ring's partial-attention merge assumes logsumexp carries one
        # entry per *query* row.  The mem-efficient kernel returns LSE sized
        # max(q_len, kv_len) instead (verified on torch 2.11), which breaks
        # the merge with a shape error; math would silently skip the ring.
        # Restrict to the flash/cuDNN kernels, whose LSE is q_len-shaped.
        #
        # Buffers are not restored on exit: autograd saves input/target ids
        # (embedding and cross-entropy backward need them), and the restore
        # resize_+copy_ would bump their versions and abort backward.  The
        # caller consumes the batch inside the context, so shards are final.
        with (
            sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]),
            context_parallel(
                self.topology.cp_mesh,
                buffers=list(buffers),
                buffer_seq_dims=list(seq_dims),
                no_restore_buffers=set(buffers),
            ),
        ):
            yield

    def mean_loss(
        self, loss_sum: Tensor, token_count: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Global-mean loss and its cp-scaled training counterpart.

        Returns ``(mean, scaled, count)``: ``mean`` is the true global mean (sum
        over the whole cp group divided by the global token count — a plain
        value for logging/validation) and ``scaled = local_sum * cp_size /
        global_count`` is the tensor to backward.  Data-parallel gradient
        reducers average over groups containing all cp peers, so without
        the ``cp_size`` factor the averaged gradient would be ``1/cp`` of
        the single-device value.
        """
        stats = torch.stack(
            [
                loss_sum.detach().float(),
                token_count.detach().float(),
            ]
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=self.topology.cp_group)
        total, count = stats[0], stats[1].clamp(min=1.0)
        mean = (total / count).detach()
        scaled = loss_sum * (self.size / count)
        return mean, scaled, stats[1]

    def evaluate_token_mean(
        self, strategy: TokenMeanStrategy, batch: Dict[str, Tensor]
    ) -> Dict[str, Any]:
        """Run a token-mean strategy under CP sharding and rescale to global mean."""
        if getattr(strategy, "loss_reduction", None) is not LossReduction.TOKEN_MEAN:
            raise ValueError(
                f"{type(strategy).__name__} does not declare a token-mean "
                f"loss reduction; context parallelism cannot shard it"
            )
        batch = strategy.prepare_batch(batch)
        buffers, seq_dims = strategy.shard_spec(batch)
        with self.shard(buffers, seq_dims):
            forward = strategy.forward_tokens(batch)
            tokens = strategy.reduce_loss(forward, batch)
        mean, scaled, count = self.mean_loss(tokens.loss_sum, tokens.token_count)
        output = strategy.token_loss_output(scaled, mean, forward)
        output["normalizer"] = (
            count.detach()
            if getattr(strategy, "_defer_metric_sync", False)
            else float(count.item())
        )
        return output


def reduce_microbatch_output(
    strategy: Any, batch: Dict[str, Any], real_count: int
) -> Dict[str, Any]:
    """Collect and sum ``strategy.loss_outputs(batch)`` for one microbatch."""
    outputs = list(strategy.loss_outputs(batch))
    if not outputs:
        raise RuntimeError("strategy update produced no loss")
    if len(outputs) == 1:
        output = outputs[0]
        return {
            "loss": output["loss"],
            "metrics": dict(output["metrics"]),
            "normalizer": output.get("normalizer", float(real_count)),
        }
    count = float(outputs[0].get("normalizer", real_count))
    if any(float(output.get("normalizer", real_count)) != count for output in outputs):
        raise RuntimeError("losses in one microbatch must share a normalizer")
    metrics: Dict[str, Any] = {}
    for output in outputs:
        for name, value in output["metrics"].items():
            metrics[name] = (
                metrics[name] + value
                if name in metrics
                else (value.detach() if isinstance(value, Tensor) else float(value))
            )
    return {
        "loss": sum(output["loss"] for output in outputs),
        "metrics": metrics,
        "normalizer": count,
    }
