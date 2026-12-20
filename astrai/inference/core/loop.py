"""Single-process driver for shared training and inference model execution."""

import logging
import threading
import uuid
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, List, Optional, Sequence, Tuple, TypeVar

import torch

from astrai.config.inference_config import normalize_eos_token_ids
from astrai.extension.runtime import use_op_selection
from astrai.inference.cache import BlockPool
from astrai.inference.caps import BlockCap
from astrai.inference.core.request import Request, RequestStatus, validate_prompt_ids
from astrai.inference.core.scheduler import Scheduler
from astrai.inference.core.versioning import PolicyVersionGuard
from astrai.inference.types import (
    FINISH_ABORTED,
    FINISH_CANCELLED,
    EngineConfig,
    GenerationResult,
    RequestSpec,
    map_finish_reason,
    normalize_hf_generation_config,
)
from astrai.inference.worker.model_runner import GPUModelRunner, select_inference_ops
from astrai.model.automodel import AutoModel
from astrai.model.kv_cache import cache_layout_from_config

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _synchronous(method):
    @wraps(method)
    def synchronized(self, *args, **kwargs):
        with self.exclusive():
            return method(self, *args, **kwargs)

    return synchronized


class EngineLoop:
    """Own the Scheduler, model runner, loop, and policy operation boundary."""

    def __init__(
        self,
        model: AutoModel,
        config: Optional[EngineConfig] = None,
        *,
        cache: Optional[BlockPool] = None,
        default_eos_ids: Optional[Sequence[int]] = None,
    ):
        cfg = config if config is not None else EngineConfig()
        self.config = cfg
        model_cfg = model.config
        self.max_seq_len = (
            cfg.max_seq_len
            if cfg.max_seq_len is not None
            else model_cfg.max_position_embeddings
        )
        if self.max_seq_len is None:
            raise ValueError("max_seq_len must be provided as argument or model config")
        self.device = cfg.device or next(model.parameters()).device
        self.dtype = cfg.dtype or next(model.parameters()).dtype
        self.op_selection = select_inference_ops(model_cfg, self.device, self.dtype)
        self.enable_overlap = cfg.enable_overlap
        if cache is None:
            pool_kwargs = {}
            if cfg.page_size is not None:
                pool_kwargs["page_size"] = cfg.page_size
            if cfg.kv_tokens is not None:
                pool_kwargs["n_tokens"] = cfg.kv_tokens
            layout = cache_layout_from_config(model_cfg)
            cache = BlockPool(
                n_layers=layout.n_kv_layers,
                n_kv_heads=layout.n_kv_heads,
                head_dim=layout.head_dim,
                max_batch_size=cfg.max_batch_size,
                max_seq_len=self.max_seq_len,
                device=self.device,
                dtype=self.dtype,
                kv_layer_indices=layout.kv_layer_indices,
                recurrent_spec=layout.recurrent_spec,
                recurrent_layer_indices=layout.recurrent_layer_indices,
                latent_spec=layout.latent_spec,
                latent_layer_indices=layout.latent_layer_indices,
                **pool_kwargs,
            )
        if default_eos_ids is None:
            hf_cfg = normalize_hf_generation_config(
                getattr(model, "generation_config", None)
            )
            eos_ids = normalize_eos_token_ids(hf_cfg.get("eos_token_id"))
        else:
            eos_ids = normalize_eos_token_ids(list(default_eos_ids))
        self.scheduler = Scheduler(
            max_batch_size=cfg.max_batch_size,
            max_seq_len=self.max_seq_len,
            cache=cache,
            token_budget=cfg.token_budget,
            policy_version=cfg.policy_version,
            default_eos_ids=eos_ids,
        )
        with use_op_selection(self.op_selection):
            self.model_runner = GPUModelRunner(
                model=model,
                pool=cache,
                device=self.device,
                dtype=self.dtype,
                enable_cuda_graph=cfg.enable_cuda_graph,
            )
            if self.model_runner.cuda_graph_enabled:
                self._warmup_cuda_graphs()
        self._policy_guard = PolicyVersionGuard(
            cfg.policy_version,
            ensure_ready=self._ensure_weight_update_ready,
            on_commit=self.scheduler.kv_manager.clear_prefix_cache,
        )
        self.lock = self._policy_guard.lock
        self.stop_event = threading.Event()
        self.loop_thread = None
        self._lifecycle_lock = threading.Lock()
        self._admissions = deque()
        self._cancellations = deque()
        self._pending_cancels = set()
        self._pending = deque()
        self._closing = False
        self._shutdown_failed = False

    @torch.inference_mode()
    def _warmup_cuda_graphs(self):
        runner = self.model_runner
        cache = self.scheduler.kv_manager
        maximum = cache.pool.max_batch_size
        sizes = {1 << i for i in range(maximum.bit_length())}
        for size in sorted(sizes | {maximum}):
            requests = [Request(f"_warmup_{i}", [0]) for i in range(size)]
            try:
                if not all(cache.alloc(requests)):
                    continue
                for step in range(2):
                    if not all(cache.alloc(requests, [step + 1] * size)):
                        break
                    runner.warmup_decode(
                        [r.execution("decode", step, 1) for r in requests]
                    )
            finally:
                runner.synchronize()
                cache.free(requests)

    @property
    def model(self):
        return self.model_runner.model

    @property
    def max_batch_size(self):
        return self.scheduler.max_batch_size

    @property
    def policy_version(self):
        return self._policy_guard.policy_version

    @property
    def cuda_graph_enabled(self):
        return self.model_runner.cuda_graph_enabled

    def set_event_sink(self, sink):
        with self.lock:
            self.scheduler.set_event_sink(sink)

    def submit(self, specs: Sequence[RequestSpec]) -> Future[List[str]]:
        """Queue a tokenized batch for validation and admission by the running loop."""
        batch = tuple(specs)
        with self._lifecycle_lock:
            self.ensure_accepting()
            if self.loop_thread is None or not self.loop_thread.is_alive():
                raise RuntimeError("scheduler must be running to submit requests")
            reply: Future[List[str]] = Future()
            self._admissions.append((batch, reply))
            self.scheduler.wake()
        return reply

    def cancel(self, request_id: str) -> bool:
        with self._lifecycle_lock:
            thread = self.loop_thread
            running = (
                thread is not None
                and thread.is_alive()
                and thread is not threading.current_thread()
                and not self._closing
            )
            if running:
                if request_id in self._pending_cancels:
                    return False
                state = self.scheduler._states.get(request_id)
                in_admissions = any(
                    spec.request_id == request_id
                    for specs, _ in self._admissions
                    for spec in specs
                )
                if (state is None or state.terminal_emitted) and not in_admissions:
                    return False
                self._pending_cancels.add(request_id)
                self._cancellations.append(request_id)
                self.scheduler.wake()
                return True
        with self.lock:
            return self.scheduler.cancel(request_id)

    def get_stats(self):
        with self.lock:
            stats = self.scheduler.get_stats()
            stats["policy_version"] = self.policy_version
            return stats

    def update_weights(self, policy_version: int) -> int:
        with self.lock:
            version = self._policy_guard.update_weights(policy_version)
            self.scheduler.set_policy_version(version)
            return version

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        with self.lock:
            result = self._policy_guard.apply_weight_update(policy_version, update)
            self.scheduler.set_policy_version(self.policy_version)
            return result

    def with_policy_snapshot(self, inspect: Callable[[int], T]) -> T:
        return self._policy_guard.with_policy_snapshot(inspect)

    def _release_finished(self):
        self.scheduler.release_finished(safe_to_release=not self._shutdown_failed)

    @property
    def pending(self):
        return tuple(self._pending)

    def ensure_accepting(self):
        if self._closing or self._shutdown_failed:
            raise RuntimeError(
                "engine is stopping or stopped; start it before submitting"
            )

    def _ensure_weight_update_ready(self):
        if self.loop_thread is not None and self.loop_thread.is_alive():
            raise RuntimeError("Stop the scheduler before updating model weights")
        if self.scheduler.has_requests():
            raise RuntimeError("Cannot update model weights while requests are queued")
        self.drain()
        self._release_finished()
        if self._shutdown_failed or self.scheduler.has_outstanding():
            raise RuntimeError("Cannot update weights before execution is drained")

    @contextmanager
    def exclusive(self):
        """Synchronous score/rollout may share an idle loop, never live work."""
        with self.lock:
            self.drain()
            self._release_finished()
            if self._admissions or self.scheduler.has_requests():
                raise RuntimeError(
                    "Cannot run synchronous inference with queued requests"
                )
            if self._shutdown_failed:
                raise RuntimeError("engine execution has not drained safely")
            try:
                yield
            except BaseException as error:
                # Include partial setup and forwards that failed before a
                # handle existed. Failed fences retain the request/KV registry.
                self.fence()
                self._shutdown(error)
                raise

    def fence(self):
        try:
            self.model_runner.synchronize()
        except BaseException:
            self._shutdown_failed = True
            raise

    def _dispatch(self, plan):
        for pending in self.model_runner.execute_model(plan):
            self._pending.append(pending)

    def resolve(self, pending):
        return self.scheduler.update_from_output(pending.commit(), self.policy_version)

    def drain(self, count=None):
        remaining = len(self._pending) if count is None else count
        while remaining and self._pending:
            pending = self._pending[0]
            self.resolve(pending)
            self._pending.popleft()
            remaining -= 1
        latest = self.model_runner.peek_pending()
        if latest is not None and latest.committed:
            self.model_runner.clear_pending()

    def _step_sync(self, requests, return_logprobs: bool = False):
        with self.lock:
            self.drain()
            plan = self.scheduler.schedule(
                requests, self.policy_version, return_logprobs=return_logprobs
            )
            try:
                self._dispatch(plan)
                self.drain()
            except BaseException:
                self.fence()
                self._discard_pending()
                raise
        return (
            [r for r in requests if r.status != RequestStatus.ABORTED],
            [r for r in requests if r.status == RequestStatus.ABORTED],
        )

    def _can_overlap(self, active):
        if not self.enable_overlap or not active:
            return False
        if any(
            not r.prefill_complete
            or r.sampling.frequency_penalty
            or any(not isinstance(c, BlockCap) for c in r.sampling.caps)
            or r.next_pos >= self.scheduler.max_seq_len
            or (r.max_tokens is not None and r.output_tokens + 1 >= r.max_tokens)
            for r in active
        ):
            return False
        if self._pending:
            last = self._pending[-1].snapshot
            return (
                len(self._pending) == 1
                and all(r.phase == "decode" for r in last.requests)
                and last.identities == tuple(r.identity for r in active)
            )
        return True

    def tick(self):
        scheduler = self.scheduler
        self._release_finished()
        scheduler.admit_requests(safe_to_release=not self._shutdown_failed)
        active = scheduler.active_requests()
        overlap = self._can_overlap(active)
        if self._pending and not overlap:
            self.drain()
            self._release_finished()
            scheduler.admit_requests(safe_to_release=not self._shutdown_failed)
            active = scheduler.active_requests()
            overlap = self._can_overlap(active)
        if not active:
            self.drain()
            self._release_finished()
            return False
        old_count = len(self._pending)
        plan = scheduler.schedule(active, self.policy_version)
        if (
            old_count
            and overlap
            and plan.identities != self._pending[-1].snapshot.identities
        ):
            # KV extension may shrink a previously steady batch. Its host
            # input snapshots are then stale and the D2D relay cannot match.
            scheduler.rollback_schedule(plan)
            self.drain()
            self._release_finished()
            active = scheduler.active_requests()
            plan = scheduler.schedule(active, self.policy_version)
            overlap = False
        self._dispatch(plan)
        if (
            overlap
            and plan.requests
            and all(r.phase == "decode" for r in plan.requests)
        ):
            # Launch N+1 before resolving N; at most one handle stays in flight.
            self.drain(old_count)
        else:
            self.drain()
        self._release_finished()
        return True

    def _discard_pending(self):
        """Only after synchronize succeeded, forget results that cannot apply."""
        for pending in self._pending:
            if pending._ring is not None:
                pending._ring.release(pending)
        self._pending.clear()
        self.model_runner.clear_pending()
        self.scheduler.discard_outstanding()

    def _shutdown(self, error=None):
        try:
            self._drain_shutdown(error)
        except BaseException as failure:
            self._shutdown_failed = True
            # Consumer completion and resource retirement are independent.
            # A failed fence quarantines KV, never the terminal error event.
            self.scheduler.abort_all(FINISH_CANCELLED, error=error or failure)
            raise

    def _drain_shutdown(self, error=None):
        if self._shutdown_failed:
            self.fence()
            self._shutdown_failed = False
        try:
            self.drain()
        except BaseException as drain_error:
            # A bad output must not skip fencing or prevent other resources
            # from being reclaimed. If the fence fails, retain all KV state.
            try:
                self.fence()
            except BaseException:
                self._shutdown_failed = True
                raise
            self._discard_pending()
            error = error or drain_error
        if self.scheduler.has_outstanding():
            # Includes a group whose forward raised before yielding a handle.
            try:
                self.fence()
            except BaseException:
                self._shutdown_failed = True
                raise
            self._discard_pending()
        self.scheduler.abort_all(FINISH_CANCELLED, error=error)
        self._release_finished()
        self._shutdown_failed = False

    def _run_busy_loop(self):
        error = None
        try:
            with use_op_selection(self.op_selection):
                while not self.stop_event.is_set():
                    with self.lock:
                        # A bounded snapshot gives a busy producer and decode a turn each.
                        for _ in range(len(self._admissions)):
                            specs, reply = self._admissions.popleft()
                            if reply.set_running_or_notify_cancel():
                                try:
                                    requests = [
                                        Request.from_spec(
                                            spec,
                                            max_seq_len=self.max_seq_len,
                                            default_eos_ids=self.scheduler.stop_ids,
                                            truncate_prompt=True,
                                            emit_events=True,
                                        )
                                        for spec in specs
                                    ]
                                    ids = self.scheduler.enqueue(
                                        requests, emit_events=True
                                    )
                                except BaseException as exc:
                                    reply.set_exception(exc)
                                    if not isinstance(exc, Exception):
                                        raise
                                else:
                                    reply.set_result(ids)
                        with self._lifecycle_lock:
                            cancels = list(self._cancellations)
                            self._cancellations.clear()
                        for request_id in cancels:
                            self.scheduler.cancel(request_id)
                        if cancels:
                            with self._lifecycle_lock:
                                self._pending_cancels.difference_update(cancels)
                        work = self.tick()
                    if not work:
                        if self.scheduler.has_requests():
                            # Allocator pressure with a nonempty waiting queue.
                            self.stop_event.wait(0.005)
                        else:
                            self.scheduler.wait_for_requests(timeout=0.05)
        except BaseException as exc:
            error = exc
            self.stop_event.set()
            logger.exception("EngineLoop loop crashed")
        finally:
            with self._lifecycle_lock:
                self._closing = True
                admissions, self._admissions = self._admissions, deque()
                self._cancellations.clear()
                self._pending_cancels.clear()
            for _, reply in admissions:
                if reply.set_running_or_notify_cancel():
                    reply.set_exception(
                        error or RuntimeError("engine stopped before admission")
                    )
            with self.lock:
                try:
                    self._shutdown(error)
                except BaseException:
                    logger.exception("EngineLoop could not safely drain; retaining KV")

    def start(self):
        with self.lock, self._lifecycle_lock:
            if self.loop_thread is not None and self.loop_thread.is_alive():
                return
            if self._shutdown_failed:
                raise RuntimeError("engine must drain safely before restart")
            self._closing = False
            self.stop_event.clear()
            self.loop_thread = threading.Thread(target=self._run_busy_loop, daemon=True)
            self.loop_thread.start()

    def stop(self, timeout=2.0):
        with self._lifecycle_lock:
            self._closing = True
            self.stop_event.set()
            self.scheduler.wake()
            thread = self.loop_thread
        # Never join under the generation mutex: loop/finally needs it to drain.
        if thread is threading.current_thread():
            return False
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is not None and thread.is_alive():
            logger.warning("EngineLoop stop timed out; retaining thread and KV state")
            return False
        with self.lock:
            if self.loop_thread is not thread:
                # A completed predecessor may have been explicitly restarted
                # while join ran without the lock. Never clean its successor.
                return False
            self._shutdown()
            self.loop_thread = None
        return True

    def _execute_requests(
        self, requests: List[Request], return_logprobs: bool = False
    ) -> None:
        """Drive tokenized requests through admission and execution to terminal."""
        self.scheduler.enqueue(requests, emit_events=False)
        try:
            with use_op_selection(self.op_selection):
                while any(not request.terminal_emitted for request in requests):
                    self.scheduler.admit_requests()
                    active = self.scheduler.active_requests()
                    if not active:
                        self.scheduler.reject_waiting_for_capacity()
                        break
                    _, aborted = self._step_sync(
                        active, return_logprobs=return_logprobs
                    )
                    for request in aborted:
                        self.scheduler.finish(
                            request,
                            FINISH_ABORTED,
                            error_reason="kv_cache_extension_failed",
                        )
                    self._release_finished()
        finally:
            self.drain()
            for request in requests:
                if not request.terminal_emitted:
                    self.scheduler.finish(
                        request, FINISH_ABORTED, error_reason="execution_failed"
                    )
            self._release_finished()

    @_synchronous
    def run(
        self,
        specs: Sequence[RequestSpec],
        *,
        return_logprobs: bool = False,
    ) -> List[GenerationResult]:
        """Generate a synchronous tokenized batch and return structured results in order."""
        requests: List[Optional[Request]] = []
        errors: List[Optional[str]] = []
        default_eos = self.scheduler.stop_ids
        for spec in specs:
            ids, _, error = validate_prompt_ids(
                spec.prompt_ids, self.max_seq_len, max_tokens=spec.max_tokens
            )
            request = None
            if error is None and ids is not None:
                request = Request.from_spec(
                    spec,
                    max_seq_len=self.max_seq_len,
                    default_eos_ids=default_eos,
                    truncate_prompt=False,
                    emit_events=False,
                    id_prefix="batch",
                )
            requests.append(request)
            errors.append(error)

        live = [request for request in requests if request is not None]
        if live:
            self._execute_requests(live, return_logprobs=return_logprobs)

        results: List[GenerationResult] = []
        for request, error in zip(requests, errors):
            if request is None:
                results.append(GenerationResult([], [], "rejected", error))
            else:
                reason = (
                    "rejected"
                    if request.error_reason
                    else map_finish_reason(request.finish_reason)
                )
                results.append(
                    GenerationResult(
                        list(request.output_ids),
                        list(request.output_logprobs),
                        reason,
                        request.error_reason,
                    )
                )
        return results

    @_synchronous
    def score(
        self,
        pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
        *,
        per_token: bool = False,
    ) -> List[Any]:
        """Score tokenized ``(prompt_ids, continuation_ids)`` pairs."""
        requests: List[Optional[Request]] = []
        for prompt_ids, cont_ids in pairs:
            if (
                not prompt_ids
                or not cont_ids
                or len(prompt_ids) + len(cont_ids) > self.max_seq_len
            ):
                requests.append(None)
                continue
            request = Request(
                f"score_{uuid.uuid4().hex}",
                list(prompt_ids) + list(cont_ids),
                max_tokens=0,
            )
            request.cont_len = len(cont_ids)
            if not self.scheduler.reserve(request):
                requests.append(None)
                continue
            requests.append(request)
        live = [r for r in requests if r is not None]
        results = {}
        try:
            if live:
                with use_op_selection(self.op_selection):
                    scored = self.model_runner.execute_score(
                        [r.execution("score", 0, len(r.prompt_ids)) for r in live],
                        per_token=per_token,
                    )
                results = {r.request_id: value for r, value in zip(live, scored)}
        finally:
            self.fence()
            for request in live:
                self.scheduler.release(request)
        return [results.get(r.request_id) if r is not None else None for r in requests]
