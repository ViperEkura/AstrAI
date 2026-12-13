"""Request state, KV accounting, scheduling, and result application."""

import logging
import threading
import time
import uuid
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

from astrai.config.inference_config import (
    DEFAULT_INFERENCE_CONFIG,
    normalize_eos_token_ids,
    resolve_generation_parameters,
)
from astrai.inference.cache import BlockPool
from astrai.inference.caps import LogitCap
from astrai.inference.core.cache_manager import CacheManager
from astrai.inference.core.metrics import MetricsCollector
from astrai.inference.core.request import (
    Request,
    RequestStatus,
    encode_one,
    validate_prompt_ids,
)
from astrai.inference.interface import (
    ExecutionRequest,
    ModelRunnerOutput,
    SchedulerOutput,
)
from astrai.inference.types import (
    FINISH_ABORTED,
    FINISH_CANCELLED,
    FINISH_LENGTH,
    FINISH_REJECTED,
    FINISH_STOP_TOKEN,
    OutputEvent,
    OutputEventSink,
    RequestError,
    RequestFinished,
    SamplingParams,
    TokenDelta,
)

logger = logging.getLogger(__name__)
_config = DEFAULT_INFERENCE_CONFIG


class Scheduler:
    """Own request lifecycle and KV state; mutations run under EngineLoop's lock."""

    def __init__(
        self,
        tokenizer,
        max_batch_size: int,
        max_seq_len: int,
        cache: BlockPool,
        token_budget: Optional[int] = None,
        policy_version: int = 0,
        generation_config: Optional[Dict] = None,
    ):
        self.max_seq_len = max_seq_len
        self._cache = cache
        self._metrics = MetricsCollector()
        self._kv_manager = CacheManager(cache)
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.waiting = deque()
        self.running: List[Request] = []
        self._request_event = threading.Event()
        self._total_requests = 0
        self._total_tokens = 0
        self._cancelled_total = 0
        self.generation_config = (
            generation_config.to_dict()
            if hasattr(generation_config, "to_dict")
            else dict(generation_config or {})
        )
        self.refresh_stop_ids()
        effective_budget = token_budget or _config.max_num_batched_tokens or None
        if effective_budget is not None and effective_budget <= 0:
            raise ValueError("token_budget must be positive or None")
        self._token_budget = effective_budget
        self._event_sink: Optional[OutputEventSink] = None
        self._states: Dict[str, Request] = {}
        self._step_id = 0
        self._policy_version = policy_version
        self._planned = {}
        self._pending_order = {}
        self._ready = {}

    @property
    def stop_ids(self):
        return self._stop_ids

    @property
    def kv_manager(self):
        return self._kv_manager

    @property
    def cache(self):
        return self._cache

    @property
    def metrics(self):
        return self._metrics

    def has_requests(self):
        return bool(self.running or self.waiting)

    def wait_for_requests(self, timeout):
        if not self.has_requests():
            self._request_event.wait(timeout)
        self._request_event.clear()

    def wake(self):
        self._request_event.set()

    def has_outstanding(self):
        return bool(self._planned)

    def set_policy_version(self, policy_version):
        self._policy_version = policy_version

    def refresh_stop_ids(self):
        self._stop_ids = frozenset(
            normalize_eos_token_ids(self.generation_config.get("eos_token_id"))
        )

    def set_event_sink(self, sink):
        self._event_sink = sink

    def _emit_events(self, events: List[OutputEvent]):
        if not events or self._event_sink is None:
            return
        try:
            self._event_sink(events)
        except Exception:
            logger.exception("output event sink failed")

    def remember(self, request):
        current = self._states.get(request.request_id)
        if current is not None and current is not request:
            raise ValueError(f"duplicate live request id: {request.request_id}")
        if request.eos_token_ids is None:
            request.eos_token_ids = self._stop_ids
        self._states[request.request_id] = request
        request.input_tokens = len(request.prompt_ids)

    def add_request(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        request_id: Optional[str] = None,
        prompt_ids: Optional[List[int]] = None,
        **kwargs,
    ) -> str:
        request_id = request_id or f"req_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        if prompt_ids is None:
            prompt_ids = encode_one(self.tokenizer, prompt)
        if not prompt_ids:
            raise ValueError("prompt encoded to zero tokens; refusing to schedule")
        return self.add_requests(
            [prompt],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=frequency_penalty,
            rep_window=rep_window,
            request_ids=[request_id],
            prompts_ids=[prompt_ids],
            **kwargs,
        )[0]

    _ALLOWED_GENERATION_KWARGS = frozenset(
        {
            "eos_token_id",
            "num_beams",
            "num_return_sequences",
            "repetition_penalty",
            "min_length",
            "min_new_tokens",
            "stop_strings",
        }
    )

    @classmethod
    def _resolve_overrides(
        cls,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        sampling: Optional[SamplingParams] = None,
        caps: Optional[Sequence[LogitCap]] = None,
        generation_config: Optional[Dict] = None,
        max_new_tokens: Optional[int] = None,
        max_length: Optional[int] = None,
        do_sample: Optional[bool] = None,
        generation_kwargs: Optional[Dict] = None,
    ):
        extra = generation_kwargs or {}
        unknown = extra.keys() - cls._ALLOWED_GENERATION_KWARGS
        if unknown:
            raise TypeError(f"Unexpected generation parameters: {sorted(unknown)}")
        overrides = (
            generation_config.to_dict()
            if hasattr(generation_config, "to_dict")
            else dict(generation_config or {})
        )
        if sampling is not None:
            overrides.setdefault("temperature", sampling.temperature)
            overrides.setdefault("top_p", sampling.top_p)
            overrides.setdefault("top_k", sampling.top_k)
            frequency_penalty = sampling.frequency_penalty
            rep_window = sampling.rep_window
        seed = sampling.seed if sampling is not None else None
        resolved_caps: Tuple[LogitCap, ...] = ()
        if caps is not None:
            resolved_caps = tuple(caps)
        elif sampling is not None and sampling.caps:
            resolved_caps = tuple(sampling.caps)
        for name, value in (
            ("temperature", temperature),
            ("top_p", top_p),
            ("top_k", top_k),
            ("do_sample", do_sample),
            ("max_new_tokens", max_new_tokens),
            ("max_length", max_length),
        ):
            if value is not None:
                overrides[name] = value
        if max_tokens is not None:
            if max_new_tokens is not None:
                raise ValueError("pass max_new_tokens or max_tokens, not both")
            overrides["max_new_tokens"] = max(0, max_tokens)
        overrides.update(extra)
        return overrides, frequency_penalty, rep_window, seed, resolved_caps

    def validate_request(
        self,
        prompt_length: int,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        sampling: Optional[SamplingParams] = None,
        caps: Optional[Sequence[LogitCap]] = None,
        generation_config: Optional[Dict] = None,
        max_new_tokens: Optional[int] = None,
        max_length: Optional[int] = None,
        do_sample: Optional[bool] = None,
        **generation_kwargs,
    ) -> Dict:
        """Validate generation parameters eagerly before queuing or streaming."""
        overrides, *_ = self._resolve_overrides(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=frequency_penalty,
            rep_window=rep_window,
            sampling=sampling,
            caps=caps,
            generation_config=generation_config,
            max_new_tokens=max_new_tokens,
            max_length=max_length,
            do_sample=do_sample,
            generation_kwargs=generation_kwargs,
        )
        return resolve_generation_parameters(
            self.generation_config, overrides, prompt_length, self.max_seq_len
        )

    def add_requests(
        self,
        prompts: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        request_ids: Optional[List[str]] = None,
        prompts_ids: Optional[List[List[int]]] = None,
        *,
        sampling: Optional[SamplingParams] = None,
        caps: Optional[Sequence[LogitCap]] = None,
        generation_config: Optional[Dict] = None,
        max_new_tokens: Optional[int] = None,
        max_length: Optional[int] = None,
        do_sample: Optional[bool] = None,
        **generation_kwargs,
    ) -> List[str]:
        """Encode and validate a batch before registering any request.

        Explicit keyword arguments override generation_config, which overrides
        model defaults. eos_token_id=None or [] disables EOS stopping.
        """
        unknown = generation_kwargs.keys() - self._ALLOWED_GENERATION_KWARGS
        if unknown:
            raise TypeError(f"Unexpected generation parameters: {sorted(unknown)}")
        if prompts is not None and not prompts:
            return []
        if prompts_ids is None:
            if prompts is None:
                raise TypeError("prompts or prompts_ids is required")
            encoded = self.tokenizer.encode(list(prompts))
            if not isinstance(encoded, list) or len(encoded) != len(prompts):
                raise ValueError("batch tokenizer returned unexpected shape")
        else:
            if prompts is not None and len(prompts_ids) != len(prompts):
                raise ValueError("prompts_ids must match prompts in length")
            encoded = prompts_ids
        if request_ids is not None and len(request_ids) != len(encoded):
            raise ValueError("request_ids must match prompts in length")
        if not encoded:
            return []

        overrides, frequency_penalty, rep_window, seed, resolved_caps = (
            self._resolve_overrides(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                frequency_penalty=frequency_penalty,
                rep_window=rep_window,
                sampling=sampling,
                caps=caps,
                generation_config=generation_config,
                max_new_tokens=max_new_tokens,
                max_length=max_length,
                do_sample=do_sample,
                generation_kwargs=generation_kwargs,
            )
        )
        defaults = self.generation_config
        request_ids_out: List[str] = []
        requests: List[Request] = []
        stamp = time.time()
        for i, raw_ids in enumerate(encoded):
            prompt_ids, _, error = validate_prompt_ids(
                raw_ids, self.max_seq_len, truncate=True
            )
            if error is not None or prompt_ids is None:
                raise ValueError(
                    f"prompt {i} encoded to zero tokens; refusing to schedule"
                )
            request_id = (
                request_ids[i]
                if request_ids is not None
                else f"req_{int(stamp)}_{uuid.uuid4().hex[:8]}"
            )
            params = resolve_generation_parameters(
                defaults, overrides, len(prompt_ids), self.max_seq_len
            )
            request = Request(
                request_id=request_id,
                prompt_ids=prompt_ids,
                max_tokens=params["max_tokens"],
                sampling=SamplingParams(
                    temperature=params["temperature"],
                    top_p=params["top_p"],
                    top_k=params["top_k"],
                    frequency_penalty=frequency_penalty,
                    rep_window=rep_window,
                    seed=seed,
                    caps=tuple(
                        cap.with_eos(tuple(sorted(params["eos_token_ids"])))
                        for cap in resolved_caps
                    ),
                ),
                eos_token_ids=params["eos_token_ids"],
            )
            requests.append(request)
            request_ids_out.append(request_id)

        self.enqueue_tokenized_requests(requests, emit_events=True)
        return request_ids_out

    def enqueue_tokenized_requests(self, requests: List[Request], *, emit_events=False):
        """Register a whole batch atomically, including synchronous rollout work."""
        ids = [request.request_id for request in requests]
        if len(set(ids)) != len(ids) or any(rid in self._states for rid in ids):
            raise ValueError("duplicate live request id in batch")
        for request in requests:
            request.emit_events = emit_events
            self.remember(request)
            self.waiting.append(request)
            self._total_requests += 1
            self._metrics.register(request.request_id)
            if request.max_tokens is not None and request.max_tokens <= 0:
                self.finish(request, FINISH_LENGTH)
        self.release_finished()
        if requests:
            self.wake()

    def reject_waiting_for_capacity(self) -> None:
        """End a synchronous batch when no active request can free capacity."""
        for request in list(self.waiting):
            self.finish(
                request, FINISH_REJECTED, error_reason="kv_cache_allocation_failed"
            )
        self.release_finished()

    def cancel_request(self, request_id: str) -> bool:
        request = self._states.get(request_id)
        if request is None or request.terminal_emitted:
            return False
        self._cancelled_total += 1
        self.finish(request, FINISH_CANCELLED)
        self.release_finished()
        self.wake()
        return True

    def get_stats(self):
        return {
            "total_tasks": self._total_requests,
            "total_tokens": self._total_tokens,
            "running": len(self.running),
            "waiting_tasks": len(self.waiting),
            "waiting": len(self.waiting),
            "cancelled_total": self._cancelled_total,
            "kv_cache_tasks": self._kv_manager.request_count,
            **self._metrics.get_stats(),
        }

    def finish_reason(self, request):
        return (
            FINISH_STOP_TOKEN
            if request.output_ids and request.output_ids[-1] in request.eos_token_ids
            else FINISH_LENGTH
        )

    def finish(self, request, reason, *, error_reason=None, error=None, events=None):
        if request.terminal_emitted:
            return
        request.terminal_emitted = True
        request.finish_reason = reason
        request.error_reason = error_reason
        request.status = (
            RequestStatus.FINISHED
            if reason in (FINISH_LENGTH, FINISH_STOP_TOKEN) and error is None
            else RequestStatus.ABORTED
        )
        if not request.emit_events:
            return
        event = (
            RequestError(request.request_id, "execution_failed", str(error))
            if error is not None
            else RequestFinished(
                request.request_id, reason, request.input_tokens, request.output_tokens
            )
        )
        if events is None:
            self._emit_events([event])
        else:
            events.append(event)

    def abort_all(self, reason, error=None):
        events = []
        for request in list(self._states.values()):
            self.finish(request, reason, error=error, events=events)
        self._emit_events(events)

    def release_finished(self, safe_to_release=True):
        if not safe_to_release:
            return
        finished = [
            request
            for request in self._states.values()
            if request.terminal_emitted
            and not self._pending_order.get(request.identity)
        ]
        if not finished:
            return
        self._kv_manager.free(finished)
        for request in finished:
            rid = request.request_id
            self._metrics.mark_finished(
                rid, request.input_tokens, request.output_tokens
            )
            self.waiting = deque(r for r in self.waiting if r is not request)
            self.running = [r for r in self.running if r is not request]
            self._states.pop(rid)
            self._total_tokens += request.output_tokens

    def active_requests(self):
        return [r for r in self.running if not r.terminal_emitted]

    def admit_requests(self, safe_to_release=True):
        available = self.max_batch_size - len(self.running)
        if available <= 0:
            return
        failed = []
        candidates = []
        for _ in range(min(available, len(self.waiting))):
            request = self.waiting.popleft()
            if request.terminal_emitted:
                continue
            if not self._kv_manager.can_ever_fit(len(request.prompt_ids)):
                self.finish(
                    request,
                    FINISH_REJECTED,
                    error_reason="kv_cache_allocation_failed",
                )
            else:
                candidates.append(request)
        allocated = self._kv_manager.alloc(candidates) if candidates else ()
        for request, ok in zip(candidates, allocated):
            if ok:
                if not request.terminal_emitted:
                    request.status = RequestStatus.RUNNING
                    self.running.append(request)
            else:
                failed.append(request)
        self.waiting.extendleft(reversed(failed))
        self.release_finished(safe_to_release)

    def schedule(
        self, requests=None, policy_version=None, *, return_logprobs: bool = False
    ) -> SchedulerOutput:
        if policy_version is None:
            policy_version = self._policy_version
        requests = self.active_requests() if requests is None else requests
        eligible = []
        for request in requests:
            self.remember(request)
            if request.terminal_emitted:
                continue
            request.input_tokens = len(request.prompt_ids)
            if request.is_finished(request.eos_token_ids):
                self.finish(request, self.finish_reason(request))
            elif request.prefill_complete and request.next_pos >= self.max_seq_len:
                self.finish(request, FINISH_LENGTH)
            else:
                eligible.append(request)
        entries, failed = self._plan_step(eligible)
        for request in failed:
            self.finish(
                request,
                FINISH_ABORTED,
                error_reason="kv_cache_extension_failed",
            )
        self._step_id += 1
        plan = SchedulerOutput(
            self._step_id, policy_version, tuple(entries), return_logprobs
        )
        for entry in entries:
            key = (plan.step_id, entry.identity)
            self._planned[key] = (plan.policy_version, entry)
            self._pending_order.setdefault(entry.identity, deque()).append(plan.step_id)
            self._states[entry.request_id].num_computed_tokens = entry.materialized_end
        return plan

    def update_from_output(self, output: ModelRunnerOutput, policy_version=None):
        """Apply identity-addressed rows in per-request step order, exactly once."""
        if policy_version is None:
            policy_version = self._policy_version
        identities = []
        seen = set()
        for result in output.results:
            identity = result.identity
            key = (output.step_id, identity)
            planned = self._planned.get(key)
            if planned is None or output.policy_version != planned[0]:
                continue
            self._ready.setdefault(key, result)
            if identity not in seen:
                seen.add(identity)
                identities.append(identity)
        events, produced = [], []
        committed = {}
        for identity in identities:
            order = self._pending_order.get(identity)
            while order:
                key = (order[0], identity)
                result = self._ready.get(key)
                if result is None:
                    break
                version, entry = self._planned[key]
                if result.materialized_end != entry.materialized_end:
                    raise RuntimeError(
                        "worker materialization does not match scheduled window"
                    )
                if entry.samples != (result.token_id is not None):
                    raise RuntimeError(
                        "worker sampling rows do not match scheduled window"
                    )
                self._ready.pop(key)
                self._planned.pop(key)
                order.popleft()
                request = self._states.get(identity.request_id)
                if request is None or request.identity != identity:
                    continue
                if version != policy_version:
                    self.finish(
                        request,
                        FINISH_ABORTED,
                        error_reason="stale_execution",
                        events=events,
                    )
                    continue
                request.num_materialized_tokens = max(
                    request.num_materialized_tokens, result.materialized_end
                )
                if request.terminal_emitted:
                    continue
                committed[request] = result.materialized_end
                if result.token_id is not None:
                    request.output_ids.append(result.token_id)
                    request.output_tokens += 1
                    if result.logprob is not None:
                        request.output_logprobs.append(result.logprob)
                    produced.append(request)
                    if request.emit_events:
                        events.append(
                            TokenDelta(
                                request.request_id,
                                result.token_id,
                                request.output_tokens,
                            )
                        )
                    if request.is_finished(request.eos_token_ids):
                        self.finish(request, self.finish_reason(request), events=events)
            if not order:
                self._pending_order.pop(identity, None)
        if committed:
            self._kv_manager.commit(list(committed), list(committed.values()))
        self._emit_events(events)
        return produced

    def rollback_schedule(self, plan):
        """Undo only an unlaunched plan; allocated capacity can be reused.

        Older in-flight steps keep their slots and optimistic watermarks. This
        is required before re-planning a shrunken overlap batch after a drain.
        """
        for entry in plan.requests:
            key = (plan.step_id, entry.identity)
            self._planned.pop(key, None)
            self._ready.pop(key, None)
            order = self._pending_order.get(entry.identity)
            if order is not None:
                order.remove(plan.step_id)
                if not order:
                    self._pending_order.pop(entry.identity, None)
            request = self._states.get(entry.request_id)
            if request is not None and request.identity == entry.identity:
                request.num_computed_tokens = max(
                    [request.num_materialized_tokens]
                    + [
                        self._planned[(step, entry.identity)][1].materialized_end
                        for step in order or ()
                    ]
                )

    def discard_outstanding(self):
        self._planned.clear()
        self._pending_order.clear()
        self._ready.clear()
        for request in self._states.values():
            request.num_computed_tokens = request.num_materialized_tokens

    def reserve_tokenized_request(self, request, register_metrics=False):
        if request.request_id in self._states:
            raise ValueError(f"duplicate live request id: {request.request_id}")
        if not self._kv_manager.alloc([request])[0]:
            return False
        request.emit_events = False
        self.remember(request)
        if register_metrics:
            self._metrics.register(request.request_id)
        return True

    def release_tokenized_request(self, request):
        self._kv_manager.free([request])
        self._states.pop(request.request_id, None)

    def _plan_step(
        self, requests: List[Request]
    ) -> tuple[List[ExecutionRequest], List[Request]]:
        """Share the step budget across prefill windows and reserve decode KV."""
        entries: List[ExecutionRequest] = []
        groups: Dict[int, List[Request]] = {}
        decode: List[Request] = []
        for request in requests:
            if not request.prefill_complete:
                start = min(
                    max(request.num_computed_tokens, request.cached_tokens),
                    len(request.prompt_ids) - 1,
                )
                groups.setdefault(start, []).append(request)
            else:
                decode.append(request)

        remaining = self._token_budget
        for start, group in groups.items():
            for request in group:
                need = len(request.prompt_ids) - start
                count = need if remaining is None else min(need, remaining)
                if count <= 0:
                    break
                entries.append(request.execution("prefill", start, count))
                if remaining is not None:
                    remaining -= count

        failed: List[Request] = []
        if decode:
            extended = self._kv_manager.alloc(decode, [r.next_pos + 1 for r in decode])
            for request, ok in zip(decode, extended):
                if ok:
                    entries.append(request.execution("decode", request.next_pos, 1))
                else:
                    failed.append(request)
        return entries, failed
