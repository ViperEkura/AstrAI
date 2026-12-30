import logging
from collections import OrderedDict
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import torch
from torch import Tensor
from torch.distributed.fsdp import FSDPModule

from astrai import envs
from astrai.config.inference_config import DEFAULT_INFERENCE_CONFIG
from astrai.extension.attention import cuda as attention_cuda
from astrai.extension.runtime import (
    OpSelection,
    is_available,
    snapshot_op_selection,
)

if TYPE_CHECKING:
    from astrai.inference.cache import BlockPool
from astrai.inference.cache.workspace import InferenceWorkspace
from astrai.inference.interface import ExecutionRequest, SchedulerOutput
from astrai.inference.worker.batch import (
    DecodeSteadyState,
    SamplingBatchInfo,
    _build_sampling_batch_info,
    timed,
)
from astrai.inference.worker.graph import CUDAGraphRunner
from astrai.inference.worker.pending import (
    PendingExecution,
    ResultRing,
)
from astrai.inference.worker.sampler import (
    BlockCapBatchState,
    BlockCapHostCache,
    apply_logit_caps,
    sample,
)
from astrai.model.automodel import AutoModel
from astrai.model.kv_cache import PagedKVSpec, cache_layout_from_config

logger = logging.getLogger(__name__)


def select_inference_ops(config, device, dtype: torch.dtype) -> OpSelection:
    """Resolve engine attention and configure BLAS before graph capture."""
    selection = snapshot_op_selection()
    if not envs.ASTRAI_BATCH_INVARIANT:
        return selection

    if torch.device(device).type != "cuda" or dtype != torch.bfloat16:
        raise ValueError("ASTRAI_BATCH_INVARIANT=1 requires CUDA BF16 inference")
    attention_types = config.attention.layers or (config.attn_type,)
    head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
    if set(attention_types) != {"gqa"} or head_dim not in attention_cuda.HEAD_DIMS:
        raise ValueError(
            "ASTRAI_BATCH_INVARIANT=1 requires a GQA model with a supported head dimension"
        )
    if not is_available("attention"):
        raise RuntimeError(
            "ASTRAI_BATCH_INVARIANT=1 requires the native attention extension"
        )

    if not is_available("gemm"):
        # Fallback when native batch-invariant GEMM is not built.
        torch.backends.cuda.preferred_blas_library("cublaslt")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            False,
            False,
        )
    return selection.with_choices({"attention": "cuda_consistent"})


_config = DEFAULT_INFERENCE_CONFIG


class GPUModelRunner:
    """Model forward passes for prefill and decode phases (vLLM GPUModelRunner counterpart)."""

    def __init__(
        self,
        model: AutoModel,
        pool: "BlockPool",
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        enable_cuda_graph: bool = True,
    ):
        self.model = model
        self.pool = pool
        self.device = device or next(model.parameters()).device
        self.dtype = dtype or next(model.parameters()).dtype

        # Per-step decode cache for the steady-state case (same ordered
        # request set decodes one token per step).  Sampling params stay
        # constant; only positions advance.
        self._decode_cache: Optional[DecodeSteadyState] = None
        self._cap_host_cache: BlockCapHostCache = OrderedDict()
        self._cap_host_cache_limit = max(pool.max_batch_size * 4, 64)

        # The most recent submitted-but-not-necessarily-committed decode
        # step.  ``submit_decode`` consults it to refuse the one unsafe
        # overlap (frequency penalty reading stale host histories); the
        # EngineLoop's commit phase clears it.  Synchronous callers commit
        # immediately, so it is usually already consumed.
        self._pending: Optional[PendingExecution] = None

        # Async result relay: pinned depth-2 slots on a dedicated copy
        # stream.  A submitted step's tokens land here without a blocking
        # tolist; commit waits on the posted event instead.  Inert on CPU.
        self._result_ring = ResultRing(pool.max_batch_size, self.device)

        # Pre-allocated fixed-shape buffers for the decode hot path
        # (input_ids, decode mask, KV bind metadata).  Eagerly sized at init
        # so the workspace is CUDA-graph-capture friendly — no allocation
        # during capture.
        config = model.config
        layout = cache_layout_from_config(config)
        self._layout = layout
        self._config = config
        max_q_heads = config.backbone.attention.num_heads
        head_dim = layout.head_dim
        self._is_fsdp2 = any(isinstance(m, FSDPModule) for m in model.modules())
        graph_device = torch.device(self.device).type == "cuda"
        self._graph_supported = (
            graph_device
            and not self._is_fsdp2
            and layout.supports_cuda_graph(config, self.dtype)
        )
        self._workspace = InferenceWorkspace(
            max_batch_size=pool.max_batch_size,
            max_q_heads=max_q_heads,
            head_dim=head_dim,
            device=self.device,
            dtype=self.dtype,
        )

        self._graph_ctx = CUDAGraphRunner()
        self._graph_ctx.set_enabled(enable_cuda_graph and self._graph_supported)

    def _forward_context(self):
        if self._is_fsdp2:
            return torch.no_grad()
        return (
            nullcontext()
            if torch.is_inference_mode_enabled()
            else torch.inference_mode()
        )

    @property
    def cuda_graph_enabled(self) -> bool:
        return self._graph_ctx.enabled and self._graph_supported

    def warmup_decode(self, requests: List[ExecutionRequest]) -> None:
        """Warm or capture the graph for an already reserved decode batch."""
        kv = self._workspace.bind(self.pool, requests)
        self._graph_ctx.forward(
            self.model,
            key=(len(requests),),
            input_ids=self._workspace.fill_input_ids(
                [r.input_token_id for r in requests]
            ),
            kv_cache=kv,
            position_ids=kv.cache_seqlens,
        )

    def _can_direct_prefill(self, requests: List[ExecutionRequest]) -> bool:
        """Whether this prefill batch can read input K/V directly via varlen."""
        if not requests or torch.device(self.device).type != "cuda":
            return False
        if self.dtype not in (torch.bfloat16, torch.float16):
            return False
        if not is_available("attention"):
            return False
        paged = self._layout.specs_of(PagedKVSpec)
        if not paged or any(
            spec.head_dim not in attention_cuda.HEAD_DIMS for spec in paged
        ):
            return False
        return all(
            request.phase == "prefill" and request.position == 0
            for request in requests
        )

    def _pack_and_forward(
        self,
        requests: List[ExecutionRequest],
        windows: List[Tuple[int, int]],
        logits_positions: Tensor,
        *,
        timer_label: Optional[str] = None,
        direct_prefill: bool = False,
    ) -> Tensor:
        """Pack ragged token windows, bind cache workspace, and run model forward."""
        batch_sz = len(requests)
        if batch_sz > self._workspace.max_batch_size:
            raise ValueError(
                f"Batch size {batch_sz} exceeds max_batch_size "
                f"{self._workspace.max_batch_size}"
            )
        input_ids = torch.tensor(
            [
                token
                for request, (start, end) in zip(requests, windows)
                for token in request.prompt_ids[start:end]
            ],
            dtype=torch.long,
            device=self.device,
        )
        position_ids = torch.cat(
            [
                torch.arange(start, end, dtype=torch.long, device=self.device)
                for start, end in windows
            ]
        )
        timer = timed(timer_label, logger) if timer_label is not None else nullcontext()
        with self._forward_context(), timer:
            outputs = self.model(
                input_ids,
                position_ids=position_ids,
                kv_cache=self._workspace.bind(
                    self.pool, requests, direct_prefill=direct_prefill
                ),
                logits_positions=logits_positions,
            )
            return outputs["logits"]

    def execute_prefill(
        self,
        requests: List[ExecutionRequest],
        return_logprobs: bool = False,
        *,
        plan: SchedulerOutput,
    ) -> PendingExecution:
        """Pack scheduled prefill windows and sample rows that finish a prompt."""
        requests = sorted(requests, key=lambda entry: entry.request_id)
        num_tokens = [entry.num_tokens for entry in requests]
        batch_sz = len(requests)

        if any(
            r.position < 0
            or r.num_tokens <= 0
            or r.materialized_end > len(r.prompt_ids)
            for r in requests
        ):
            raise ValueError("prefill window must fit the prompt")
        sample_mask = [r.samples for r in requests]

        # Last packed position per SAMPLING request; the model projects
        # only these rows.  ``logits_positions`` indexes the PACKED rows,
        # so a sampling request's offset must include the windows of every
        # earlier request in the batch — sampling and continuation chunks
        # alike (continuation windows occupy packed rows too).
        if any(sample_mask):
            packed_ends = torch.tensor(num_tokens, dtype=torch.long).cumsum(0) - 1
            last_token_indices = packed_ends[
                torch.tensor(sample_mask, dtype=torch.bool)
            ].to(self.device)
        else:
            last_token_indices = torch.empty(0, dtype=torch.long, device=self.device)

        logits = self._pack_and_forward(
            requests,
            [(r.position, r.materialized_end) for r in requests],
            last_token_indices,
            timer_label=(
                f"execute_prefill b={batch_sz} tokens={sum(num_tokens)} "
                f"q_len={min(num_tokens)}..{max(num_tokens)}"
            ),
            direct_prefill=self._can_direct_prefill(requests),
        )

        sampling_requests = [t for t, m in zip(requests, sample_mask) if m]
        if sampling_requests:
            pending = self._submit_sample(
                logits, sampling_requests, return_logprobs, plan=plan
            )
        else:
            pending = PendingExecution(snapshot=plan)
        # Even a KV-only chunk must complete before publishing pages/freeing KV.
        if torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                pending.completion_event = torch.cuda.Event()
                pending.completion_event.record()
        return pending

    def execute_score(
        self,
        requests: List[ExecutionRequest],
        per_token: bool = False,
    ) -> List[Any]:
        """Teacher-forced log-probabilities for a batch of prompts.

        Each request's ``prompt_ids`` is the *whole* scored sequence
        (context + continuation); ``request.cont_len`` says how many trailing
        tokens of it are the continuation to score.  The model is projected
        only at the positions that predict those tokens (``logits_positions``),
        so nothing is sampled and the softmax runs over ``sum(cont_len)`` rows
        rather than over the whole batch.

        Returns per request either the summed log-probability of its continuation
        or, with ``per_token=True``, the list of per-token log-probabilities.
        """
        if not requests:
            return []

        prompt_lens = [len(t.prompt_ids) for t in requests]
        cont_lens = [t.cont_len for t in requests]
        if any(c <= 0 for c in cont_lens):
            raise ValueError("every scored request needs a non-empty continuation")
        if any(c >= p for c, p in zip(cont_lens, prompt_lens)):
            raise ValueError("continuation must be shorter than the scored sequence")

        offsets = torch.tensor(prompt_lens, dtype=torch.long).cumsum(0) - torch.tensor(
            prompt_lens, dtype=torch.long
        )
        # Position p predicts the token at p+1, so a continuation occupying
        # logical positions [P-C, P) is read from logits at [P-C-1, P-1).
        positions: List[int] = []
        flat_targets: List[int] = []
        for offset, prompt_len, cont_len, request in zip(
            offsets.tolist(), prompt_lens, cont_lens, requests
        ):
            start = offset + prompt_len - cont_len - 1
            positions.extend(range(start, start + cont_len))
            flat_targets.extend(request.prompt_ids[-cont_len:])

        logits_positions = torch.tensor(positions, dtype=torch.long, device=self.device)
        logits = self._pack_and_forward(
            requests,
            [(0, prompt_len) for prompt_len in prompt_lens],
            logits_positions,
        )

        tgt = torch.tensor(flat_targets, dtype=torch.long, device=self.device)
        logprobs = (
            torch.nn.functional.log_softmax(logits.float(), dim=-1)
            .gather(1, tgt.unsqueeze(-1))
            .squeeze(-1)
        )

        out: List[Any] = []
        cursor = 0
        for cont_len in cont_lens:
            chunk = logprobs[cursor : cursor + cont_len].tolist()
            cursor += cont_len
            out.append(chunk if per_token else sum(chunk))
        return out

    def submit_decode(
        self,
        requests: List[ExecutionRequest],
        return_logprobs: bool = False,
        *,
        plan: SchedulerOutput,
    ) -> Optional[PendingExecution]:
        """Launch one decode step without resolving any value on host.

        The submit half of the decode contract: fills input buffers, binds
        KV, replays the forward and launches sampling, then hands back a
        :class:`PendingExecution` carrying the device-resident tokens (and
        optional logprobs).  Nothing here touches host copies of the
        sampled values or mutates request output state — that is exclusively
        :meth:`PendingExecution.commit`'s job, invoked by the EngineLoop's commit
        phase.

        Frequency penalty needs each request's host-side output history at
        submit time, so a pending (not yet committed) previous step for the
        same batch would be read stale; that combination is rejected here
        (``None``) and the caller falls back to commit-then-submit.
        """
        if not requests:
            return None

        b = len(requests)

        # Validate batch size bounds
        if b > self._workspace.max_batch_size:
            raise ValueError(
                f"Batch size {b} exceeds max_batch_size "
                f"{self._workspace.max_batch_size}"
            )

        ws = self._workspace
        task_sig = tuple(t.identity for t in requests)

        # When the previous decode step ran this same ordered request set, its
        # sampled tokens are still on-device and map 1:1 onto the current
        # slots — fill input ids device-to-device.  inference_mode guards
        # the read because the source was produced under sampling's
        # inference-mode context.
        #
        # ``cache_valid`` checks the decode cache's own request signature:
        # request ids are globally unique, so equality alone proves the cached
        # tokens were sampled for exactly this ordered batch.  Req-index
        # signatures in the cache manager are deliberately NOT consulted —
        # they are recycled when freed slots are reallocated, which once
        # let a fresh batch replay a previous generation's tokens.
        cached = self._decode_cache
        cache_valid = cached is not None and cached.task_sig == task_sig
        pending_same_batch = (
            self._pending is not None
            and not self._pending.committed
            and self._pending.snapshot.identities == task_sig
        )
        info = (
            cached.sampling_info
            if cache_valid
            else _build_sampling_batch_info(requests, self.device)
        )
        if (info.meta.has_freq or info.meta.has_custom_caps) and pending_same_batch:
            # Frequency penalty subtracts per-token counts computed from the
            # host history (prompt tail + full output). With a pending step
            # in flight the histories are one step behind the device relay,
            # so the penalty would be computed against the wrong prefix.
            return None

        use_graph = (
            self._graph_ctx.enabled
            and self._graph_supported
            and self._layout.supports_cuda_graph(self._config, self.dtype)
        )
        key = (b,)
        inf_ctx = self._forward_context()
        timer_ctx = (
            timed(f"execute_decode forward b={b}", logger)
            if logger.isEnabledFor(logging.DEBUG)
            else nullcontext()
        )
        with inf_ctx:
            if cache_valid and cached.last_tokens is not None:
                input_ids = ws.fill_input_ids_from_device(cached.last_tokens)
            else:
                input_ids = ws.fill_input_ids([t.input_token_id for t in requests])
            kv_cache = ws.bind(self.pool, requests)
            cap_state: Optional[BlockCapBatchState] = None
            if info.meta.has_caps and not info.meta.has_custom_caps:
                if (
                    cache_valid
                    and cached.last_tokens is not None
                    and cached.cap_state is not None
                ):
                    cap_state = cached.cap_state
                    cap_state.advance(cached.last_tokens)
            self._decode_cache = DecodeSteadyState(task_sig, info, cap_state=cap_state)

            with timer_ctx:
                if use_graph:
                    outputs = self._graph_ctx.forward(
                        self.model,
                        key=key,
                        input_ids=input_ids,
                        kv_cache=kv_cache,
                        position_ids=kv_cache.cache_seqlens,
                    )
                else:
                    outputs = self.model(
                        input_ids,
                        kv_cache=kv_cache,
                        position_ids=kv_cache.cache_seqlens,
                    )
                logits = outputs["logits"]

            if (
                info.meta.has_caps
                and not info.meta.has_custom_caps
                and cap_state is None
            ):
                cap_state = BlockCapBatchState.from_requests(
                    requests,
                    logits.device,
                    logits.size(-1),
                    host_cache=self._cap_host_cache,
                    max_cache_entries=self._cap_host_cache_limit,
                )
                self._decode_cache.cap_state = cap_state

            pending = self._submit_sample(
                logits,
                requests,
                return_logprobs,
                info=info,
                plan=plan,
                cap_state=cap_state,
            )
        self._result_ring.post(pending)
        self._decode_cache.last_tokens = pending.tokens
        self._pending = pending
        return pending

    def _submit_sample(
        self,
        logits: Tensor,
        requests: List[ExecutionRequest],
        return_logprobs: bool = False,
        info: Optional[SamplingBatchInfo] = None,
        *,
        plan: SchedulerOutput,
        cap_state: Optional[BlockCapBatchState] = None,
    ) -> PendingExecution:
        """Sample from ``logits`` into a :class:`PendingExecution`.

        Same sampling order and frequency-penalty history assembly as
        the pre-split host path, but the result stays on device inside a
        pending step instead of being resolved to host lists.
        """
        info = info or _build_sampling_batch_info(requests, self.device)
        counts = None
        if info.meta.has_freq:
            vocab = logits.size(-1)
            # Encode each token's request row; ragged histories need no padding.
            indices = torch.tensor(
                [
                    row * vocab + token
                    for row, request in enumerate(requests)
                    for token in (
                        (
                            request.prompt_ids[-request.sampling.rep_window :]
                            if request.sampling.rep_window > 0
                            else ()
                        )
                        + request.output_ids
                    )
                ],
                dtype=torch.long,
                device="cpu",
            ).to(logits.device, non_blocking=True)
            counts = torch.zeros(
                logits.shape, dtype=torch.float32, device=logits.device
            )
            counts.view(-1).index_add_(
                0, indices, torch.ones_like(indices, dtype=counts.dtype)
            )

        # Stateless per-request/per-position streams survive request reordering,
        # worker repartitioning and scheduler compaction without touching global RNG.
        seeds = [
            None
            if task.sampling.seed is None
            else (task.sampling.seed + task.materialized_end * 0x9E3779B97F4A7C15)
            & ((1 << 63) - 1)
            for task in requests
        ]
        seed_kwargs = (
            {"seeds": seeds} if any(seed is not None for seed in seeds) else {}
        )
        if info.meta.has_caps:
            logits = apply_logit_caps(
                logits,
                requests,
                cap_state=cap_state,
                host_cache=self._cap_host_cache,
                max_cache_entries=self._cap_host_cache_limit,
            )
        result = sample(
            logits,
            temperature=info.temperatures,
            top_k=info.top_ks,
            top_p=info.top_ps,
            frequency_penalty=info.freq_penalties,
            frequency_counts=counts,
            return_logprobs=return_logprobs,
            **seed_kwargs,
            meta=info.meta,
        )
        if return_logprobs:
            tokens, logprobs = result
        else:
            tokens, logprobs = result, None

        return PendingExecution(
            snapshot=plan,
            sampled_identities=tuple(t.identity for t in requests),
            tokens=tokens,
            logprobs=logprobs,
        )

    def peek_pending(self) -> Optional[PendingExecution]:
        """The in-flight submitted step, if any (not committed)."""
        return self._pending

    def clear_pending(self) -> None:
        """Forget the last submitted step after the engine has retired it."""
        self._pending = None

    def execute_model(self, plan: SchedulerOutput):
        """Yield every launched group's handle, including KV-only prefills.

        Yielding immediately transfers resource ownership to EngineLoop even
        when a later execution group fails. The runner never commits core state.
        """
        groups = {}
        for request in plan.requests:
            key = (
                request.phase,
                request.position if request.phase == "prefill" else None,
            )
            groups.setdefault(key, []).append(request)
        for (phase, _), requests in groups.items():
            subplan = plan.select(requests)
            if phase == "prefill":
                pending = self.execute_prefill(
                    requests,
                    return_logprobs=plan.return_logprobs,
                    plan=subplan,
                )
            else:
                pending = self.submit_decode(
                    requests, plan.return_logprobs, plan=subplan
                )
                if pending is None:
                    raise RuntimeError("decode submit requires a drained history")
            yield pending

    def synchronize(self) -> None:
        """Fence work that threw before it could return an execution handle."""
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)
