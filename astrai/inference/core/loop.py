"""Single-process driver for shared training and inference model execution."""

import logging
import threading
import uuid
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, List, Optional, Tuple, TypeVar

import torch

from astrai.extension.runtime import use_op_selection
from astrai.inference.cache import BlockPool
from astrai.inference.caps import BlockCap
from astrai.inference.core.request import Request, RequestStatus, validate_prompt_ids
from astrai.inference.core.scheduler import Scheduler
from astrai.inference.core.versioning import PolicyVersionGuard
from astrai.inference.types import (
    FINISH_ABORTED,
    FINISH_CANCELLED,
    GenerationResult,
    SamplingParams,
    map_finish_reason,
)
from astrai.inference.worker.model_runner import GPUModelRunner, select_inference_ops
from astrai.model.automodel import AutoModel
from astrai.model.kv_cache import cache_layout_from_config
from astrai.tokenize.tokenizer import AutoTokenizer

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
        tokenizer: AutoTokenizer,
        max_batch_size: int = 16,
        max_seq_len: Optional[int] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        cache: Optional[BlockPool] = None,
        enable_cuda_graph: bool = True,
        policy_version: int = 0,
        enable_overlap: bool = True,
        page_size: Optional[int] = None,
        kv_tokens: Optional[int] = None,
        token_budget: Optional[int] = None,
        generation_config=None,
    ):
        if (
            isinstance(policy_version, bool)
            or not isinstance(policy_version, int)
            or policy_version < 0
        ):
            raise ValueError("policy_version must be a non-negative integer")
        config = model.config
        self.max_seq_len = (
            max_seq_len if max_seq_len is not None else config.max_position_embeddings
        )
        if self.max_seq_len is None:
            raise ValueError("max_seq_len must be provided as argument or model config")
        self.device = device or next(model.parameters()).device
        self.dtype = dtype or next(model.parameters()).dtype
        self.op_selection = select_inference_ops(config, self.device, self.dtype)
        self.enable_overlap = enable_overlap
        if cache is None:
            pool_kwargs = {}
            if page_size is not None:
                pool_kwargs["page_size"] = page_size
            if kv_tokens is not None:
                pool_kwargs["n_tokens"] = kv_tokens
            layout = cache_layout_from_config(config)
            cache = BlockPool(
                n_layers=layout.n_kv_layers,
                n_kv_heads=layout.n_kv_heads,
                head_dim=layout.head_dim,
                max_batch_size=max_batch_size,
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
        self.scheduler = Scheduler(
            tokenizer,
            max_batch_size,
            self.max_seq_len,
            cache,
            token_budget,
            policy_version,
            generation_config=generation_config
            if generation_config is not None
            else getattr(model, "generation_config", {}),
        )
        with use_op_selection(self.op_selection):
            self.model_runner = GPUModelRunner(
                model=model,
                pool=cache,
                device=self.device,
                dtype=self.dtype,
                enable_cuda_graph=enable_cuda_graph,
            )
            if self.model_runner.cuda_graph_enabled:
                self._warmup_cuda_graphs()
        self._policy_guard = PolicyVersionGuard(
            policy_version,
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

    def add_request(self, prompt: str, **kwargs) -> str:
        with self.lock:
            self.ensure_accepting()
            return self.scheduler.add_request(prompt, **kwargs)

    def add_requests(self, prompts: Optional[List[str]] = None, **kwargs) -> List[str]:
        with self.lock:
            self.ensure_accepting()
            return self.scheduler.add_requests(prompts, **kwargs)

    def enqueue_requests(self, **kwargs) -> Future[List[str]]:
        """Queue a frontend batch for validation and admission by the running loop."""
        with self._lifecycle_lock:
            self.ensure_accepting()
            if self.loop_thread is None or not self.loop_thread.is_alive():
                raise RuntimeError("scheduler must be running to enqueue requests")
            reply = Future()
            self._admissions.append((kwargs, reply))
            self.scheduler.wake()
        return reply

    def cancel_request(self, request_id: str) -> bool:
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
                    request_id in (kw.get("request_ids") or ())
                    for kw, _ in self._admissions
                )
                if (state is None or state.terminal_emitted) and not in_admissions:
                    return False
                self._pending_cancels.add(request_id)
                self._cancellations.append(request_id)
                self.scheduler.wake()
                return True
        with self.lock:
            return self.scheduler.cancel_request(request_id)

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

    def submit(self, plan):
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

    def execute_synchronously(self, requests, return_logprobs: bool = False):
        with self.lock:
            self.drain()
            plan = self.scheduler.schedule(
                requests, self.policy_version, return_logprobs=return_logprobs
            )
            try:
                self.submit(plan)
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
        self.submit(plan)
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
            dev = torch.device(self.device)
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.set_device(dev)
            with use_op_selection(self.op_selection):
                while not self.stop_event.is_set():
                    with self.lock:
                        # A bounded snapshot gives a busy producer and decode a turn each.
                        for _ in range(len(self._admissions)):
                            kwargs, reply = self._admissions.popleft()
                            if reply.set_running_or_notify_cancel():
                                try:
                                    ids = self.scheduler.add_requests(**kwargs)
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
                            self.scheduler.cancel_request(request_id)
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

    def validate_request(self, prompt_length: int, **kwargs):
        return self.scheduler.validate_request(prompt_length, **kwargs)

    def start(self):
        with self.lock, self._lifecycle_lock:
            if self.loop_thread is not None and self.loop_thread.is_alive():
                return
            if self._shutdown_failed:
                raise RuntimeError("engine must drain safely before restart")
            self.scheduler.refresh_stop_ids()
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

    @_synchronous
    def execute_requests(
        self, requests: List[Request], return_logprobs: bool = False
    ) -> None:
        """Drive tokenized requests through admission and execution to terminal."""
        self.scheduler.refresh_stop_ids()
        self.scheduler.enqueue_tokenized_requests(requests)
        try:
            with use_op_selection(self.op_selection):
                while any(not request.terminal_emitted for request in requests):
                    self.scheduler.admit_requests()
                    active = self.scheduler.active_requests()
                    if not active:
                        self.scheduler.reject_waiting_for_capacity()
                        break
                    _, aborted = self.execute_synchronously(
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
            if not self._shutdown_failed:
                self.drain()
            for request in requests:
                if not request.terminal_emitted:
                    self.scheduler.finish(
                        request, FINISH_ABORTED, error_reason="execution_failed"
                    )
            if not self._shutdown_failed:
                self._release_finished()

    def run_batch(
        self,
        prompt_ids_list: List[List[int]],
        *,
        max_tokens: Optional[int] = None,
        sampling: Optional[SamplingParams] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        rep_window: Optional[int] = None,
        return_logprobs: bool = False,
        return_details: bool = False,
        seeds: Optional[List[int]] = None,
        caps_list: Optional[List[Tuple]] = None,
    ) -> List[Any]:
        """Generate a synchronous tokenized batch and restore original request order."""
        if seeds is not None and (
            len(seeds) != len(prompt_ids_list)
            or any(
                isinstance(seed, bool)
                or not isinstance(seed, int)
                or not 0 <= seed < 2**63
                for seed in seeds
            )
        ):
            raise ValueError("seeds must contain one integer in [0, 2**63) per request")
        if caps_list is not None and len(caps_list) != len(prompt_ids_list):
            raise ValueError("caps_list must contain one entry per request")

        base = sampling if sampling is not None else SamplingParams()
        resolved_temp = base.temperature if temperature is None else temperature
        resolved_top_p = base.top_p if top_p is None else top_p
        resolved_top_k = base.top_k if top_k is None else top_k
        resolved_freq = (
            base.frequency_penalty if frequency_penalty is None else frequency_penalty
        )
        resolved_rep = base.rep_window if rep_window is None else rep_window

        requests: List[Optional[Request]] = []
        errors: List[Optional[str]] = []
        for index, raw_ids in enumerate(prompt_ids_list):
            ids, limit, error = validate_prompt_ids(
                raw_ids, self.max_seq_len, max_tokens=max_tokens
            )
            request = None
            if error is None and ids is not None:
                req_seed = base.seed if seeds is None else seeds[index]
                req_caps = base.caps if caps_list is None else tuple(caps_list[index])
                request = Request(
                    f"batch_{uuid.uuid4().hex}",
                    ids,
                    limit,
                    SamplingParams(
                        temperature=resolved_temp,
                        top_p=resolved_top_p,
                        top_k=resolved_top_k,
                        frequency_penalty=resolved_freq,
                        rep_window=resolved_rep,
                        seed=req_seed,
                        caps=req_caps,
                    ),
                )
            requests.append(request)
            errors.append(error)

        self.execute_requests(
            [request for request in requests if request is not None],
            return_logprobs=return_logprobs,
        )

        details: List[GenerationResult] = []
        for request, error in zip(requests, errors):
            if request is None:
                details.append(GenerationResult([], [], "rejected", error))
            else:
                reason = (
                    "rejected"
                    if request.error_reason
                    else map_finish_reason(request.finish_reason)
                )
                details.append(
                    GenerationResult(
                        list(request.output_ids),
                        list(request.output_logprobs),
                        reason,
                        request.error_reason,
                    )
                )
        if return_details:
            return details
        if return_logprobs:
            return [(result.token_ids, result.logprobs) for result in details]
        return [result.token_ids for result in details]

    @_synchronous
    def score_ids(self, prompt_ids_list, continuation_ids_list, per_token=False):
        if len(prompt_ids_list) != len(continuation_ids_list):
            raise ValueError("prompt and continuation lists must have equal length")
        requests = []
        for prompt_ids, cont_ids in zip(prompt_ids_list, continuation_ids_list):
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
            if not self.scheduler.reserve_tokenized_request(request):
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
            # Score has no PendingExecution, including when forward throws.
            self.fence()
            for request in live:
                self.scheduler.release_tokenized_request(request)
        return [results.get(r.request_id) if r is not None else None for r in requests]
