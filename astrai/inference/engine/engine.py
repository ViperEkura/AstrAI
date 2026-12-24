"""Unified inference engine for continuous batching (vLLM-style frontend).

The engine is the sole text/tokenizer boundary: it owns input processing
(tokenization, request-id minting, HF generation-config defaults), output
processing (detokenization, stop handling, usage), and the request tracker
bridging scheduler output events to consumers.
"""

import asyncio
import gc
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import (
    Any,
    AsyncGenerator,
    Dict,
    Generator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn

from astrai.config.inference_config import (
    normalize_eos_token_ids,
    resolve_generation_parameters,
)
from astrai.extension.runtime import OpSelection
from astrai.inference.cache import BlockPool
from astrai.inference.caps import (
    discover_tag_pairs,
    lookup_added_token_id,
    resolve_closure_caps,
)
from astrai.inference.core.loop import EngineLoop
from astrai.inference.engine.processor import (
    InputProcessor,
    OutputProcessor,
    ProcessedInput,
    encode_one,
)
from astrai.inference.engine.tracker import RequestTracker, StreamChunk
from astrai.inference.types import (
    EngineConfig,
    RequestError,
    RequestSpec,
    SamplingParams,
    TokenDelta,
    map_finish_reason,
    normalize_hf_generation_config,
)
from astrai.model import AutoModel
from astrai.tokenize import AutoTokenizer

logger = logging.getLogger(__name__)

# Whole-batch budget of a blocking generate().
_GENERATE_TIMEOUT_S = 300.0


def _place_model(
    model: nn.Module,
    *,
    device: Optional[Union[str, torch.device]],
    dtype: Optional[torch.dtype],
) -> nn.Module:
    target_dtype = dtype
    if device is not None or target_dtype is not None:
        if device is not None and torch.device(device).type == "cpu" and dtype is None:
            target_dtype = None
        model = model.to(
            **{
                k: v
                for k, v in (("device", device), ("dtype", target_dtype))
                if v is not None
            }
        )
    model.eval()
    return model


class InferenceEngine:
    """Unified inference engine backed by continuous-batching EngineLoop."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        config: Optional[EngineConfig] = None,
        *,
        cache: Optional[BlockPool] = None,
        core: Optional[EngineLoop] = None,
        generation_config: Any = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self._generation_config = normalize_hf_generation_config(
            generation_config
            if generation_config is not None
            else getattr(model, "generation_config", None)
        )
        self._default_sampling = SamplingParams.from_hf(self._generation_config)
        self._default_eos_ids = frozenset(
            normalize_eos_token_ids(self._generation_config.get("eos_token_id"))
        )
        if core is None:
            cfg = config if config is not None else EngineConfig(max_batch_size=1)
            core = EngineLoop(
                model=self.model,
                config=cfg,
                cache=cache,
                default_eos_ids=self._default_eos_ids,
            )
        self._core = core
        self._tracker = RequestTracker()
        self._core.set_event_sink(self._tracker)
        self._max_seq_len = int(core.max_seq_len)
        self._input_processor = InputProcessor(tokenizer, self._max_seq_len)
        self._tag_pairs = discover_tag_pairs(tokenizer)
        self._im_start_id = lookup_added_token_id(tokenizer, "<|im_start|>")
        self._core.start()

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        *,
        config: Optional[EngineConfig] = None,
        cache: Optional[BlockPool] = None,
        generation_config: Any = None,
    ) -> "InferenceEngine":
        """Build an engine from an already loaded model and tokenizer."""
        cfg = config if config is not None else EngineConfig()
        placed = _place_model(model, device=cfg.device, dtype=cfg.dtype)
        return cls(
            placed,
            tokenizer,
            config=cfg,
            cache=cache,
            generation_config=generation_config,
        )

    @classmethod
    def from_path(
        cls,
        param_path: Union[str, Path],
        *,
        config: Optional[EngineConfig] = None,
        cache: Optional[BlockPool] = None,
        generation_config: Any = None,
    ) -> "InferenceEngine":
        """Load model and tokenizer from ``param_path`` and build an engine."""
        path = Path(param_path)
        if not path.exists():
            raise FileNotFoundError(f"Model path does not exist: {path}")
        cfg = config if config is not None else EngineConfig()
        device = cfg.device if cfg.device is not None else "cuda"
        dtype = cfg.dtype if cfg.dtype is not None else torch.bfloat16
        model = AutoModel.from_pretrained(str(path))
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        resolved_cfg = replace(cfg, device=device, dtype=dtype)
        return cls.from_model(
            model,
            tokenizer,
            config=resolved_cfg,
            cache=cache,
            generation_config=generation_config,
        )

    def __enter__(self) -> "InferenceEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.shutdown()
        return False

    def _resolve_max_tokens(self, prompt_len: int, max_tokens: Optional[int]) -> int:
        if max_tokens is not None:
            return max(0, min(max_tokens, self._max_seq_len - prompt_len))
        return resolve_generation_parameters(
            self._generation_config, {}, prompt_len, self._max_seq_len
        )["max_tokens"]

    def _truncation_budget(self, max_tokens: Optional[int]) -> int:
        """Generation budget to reserve when left-truncating overlong prompts."""
        if max_tokens is not None:
            return max_tokens
        return self._resolve_max_tokens(0, None)

    def _build_specs(
        self,
        processed: List[ProcessedInput],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ) -> List[RequestSpec]:
        base = self._default_sampling if sampling is None else sampling
        need_closure = (
            ensure_token_closure
            or thinking_budget is not None
            or cap_budgets is not None
        )
        specs: List[RequestSpec] = []
        for item in processed:
            req_sampling = base
            if need_closure:
                closure_caps = resolve_closure_caps(
                    self._tag_pairs,
                    item.prompt_ids,
                    im_start_id=self._im_start_id,
                    ensure_token_closure=ensure_token_closure,
                    thinking_budget=thinking_budget,
                    cap_budgets=cap_budgets,
                )
                if closure_caps:
                    req_sampling = base.with_overrides(caps=(*base.caps, *closure_caps))
            specs.append(
                RequestSpec(
                    prompt_ids=tuple(item.prompt_ids),
                    max_tokens=self._resolve_max_tokens(
                        len(item.prompt_ids), max_tokens
                    ),
                    sampling=req_sampling,
                    request_id=item.request_id,
                    eos_token_ids=self._default_eos_ids,
                )
            )
        return specs

    def _submit_processed(
        self,
        processed: List[ProcessedInput],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ):
        """Register every consumer before admitting the prepared requests."""
        specs = self._build_specs(
            processed,
            sampling=sampling,
            max_tokens=max_tokens,
            ensure_token_closure=ensure_token_closure,
            cap_budgets=cap_budgets,
            thinking_budget=thinking_budget,
        )
        request_ids = [item.request_id for item in processed]
        for request_id in request_ids:
            self._tracker.register(request_id, event_capacity=self._max_seq_len + 1)
        try:
            return self._core.submit(specs)
        except BaseException:
            self._release_requests(request_ids)
            raise

    def _admit_sync(
        self,
        processed: List[ProcessedInput],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        timeout: float = _GENERATE_TIMEOUT_S,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ) -> List[str]:
        request_ids = [item.request_id for item in processed]
        admission = self._submit_processed(
            processed,
            sampling=sampling,
            max_tokens=max_tokens,
            ensure_token_closure=ensure_token_closure,
            cap_budgets=cap_budgets,
            thinking_budget=thinking_budget,
        )
        try:
            admission.result(timeout=timeout)
        except BaseException:
            if admission.cancel() or (
                admission.done() and admission.exception() is not None
            ):
                for rid in request_ids:
                    self._tracker.unregister(rid)
            else:
                self._release_requests(request_ids)
            raise
        return request_ids

    def _release_requests(self, request_ids: List[str]) -> None:
        """Cancel unfinished core work and always discard frontend bookkeeping."""
        for request_id in request_ids:
            try:
                if not self._tracker.is_finished(request_id):
                    self._core.cancel(request_id)
            except Exception:
                logger.exception("request cancellation failed for %s", request_id)
            finally:
                self._tracker.unregister(request_id)

    def generate(
        self,
        prompts: Sequence[str],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ) -> List[str]:
        """Generate text synchronously for a batch of prompts."""
        if isinstance(prompts, str):
            raise TypeError("prompts must be a sequence of strings, not a single str")
        batch = list(prompts)
        if not batch:
            return []
        if max_tokens is not None and max_tokens <= 0:
            return [""] * len(batch)

        processed = self._input_processor.process_batch(
            batch, max_tokens=self._truncation_budget(max_tokens)
        )
        request_ids = self._admit_sync(
            processed,
            sampling=sampling,
            max_tokens=max_tokens,
            ensure_token_closure=ensure_token_closure,
            cap_budgets=cap_budgets,
            thinking_budget=thinking_budget,
        )
        return self._collect_blocking(request_ids)

    def generate_completed(
        self,
        prompts: Sequence[str],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        max_in_flight: Optional[int] = None,
        idle_timeout: float = _GENERATE_TIMEOUT_S,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ) -> Generator[Tuple[int, str], None, None]:
        """Feed prompts through a sliding window, yielding ``(index, text)`` as each completes."""
        if isinstance(prompts, str):
            raise TypeError("prompts must be a sequence of strings, not a single str")
        total = len(prompts)
        if total == 0:
            return
        if max_tokens is not None and max_tokens <= 0:
            for idx in range(total):
                yield idx, ""
            return

        limit = max(
            1,
            self._core.max_batch_size * 2 if max_in_flight is None else max_in_flight,
        )
        bulk_decode = getattr(self.tokenizer, "_tokenizer", None) is not None
        active: Dict[str, int] = {}
        next_idx = 0
        completed_count = 0

        def refill() -> None:
            nonlocal next_idx
            free = limit - len(active)
            if free <= 0 or next_idx >= total:
                return
            end = min(next_idx + free, total)
            processed = self._input_processor.process_batch(
                list(prompts[next_idx:end]),
                max_tokens=self._truncation_budget(max_tokens),
            )
            self._admit_sync(
                processed,
                sampling=sampling,
                max_tokens=max_tokens,
                timeout=idle_timeout,
                ensure_token_closure=ensure_token_closure,
                cap_budgets=cap_budgets,
                thinking_budget=thinking_budget,
            )
            for offset, item in enumerate(processed):
                active[item.request_id] = next_idx + offset
            next_idx = end

        try:
            refill()
            while active:
                done_rids = [rid for rid in active if self._tracker.is_finished(rid)]
                if not done_rids:
                    self._tracker.wait_for_finished(list(active), timeout=idle_timeout)
                    done_rids = [
                        rid for rid in active if self._tracker.is_finished(rid)
                    ]
                    if not done_rids:
                        raise TimeoutError(
                            f"Generation stalled after {idle_timeout}s "
                            f"({completed_count}/{total} completed)"
                        )
                completed: List[Tuple[int, str]] = []
                for rid in done_rids:
                    idx = active.pop(rid)
                    try:
                        text = self._decode_finished(rid, bulk_decode=bulk_decode)
                    finally:
                        self._release_requests([rid])
                    completed.append((idx, text))
                    completed_count += 1
                refill()
                yield from completed
        finally:
            if active:
                self._release_requests(list(active))

    def stream(
        self,
        prompt: str,
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[Sequence[str]] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Async generation yielding structured :class:`StreamChunk` updates."""

        async def _agen():
            processed = self._input_processor.process(
                prompt, max_tokens=self._truncation_budget(max_tokens)
            )
            admission = self._submit_processed(
                [processed],
                sampling=sampling,
                max_tokens=max_tokens,
                ensure_token_closure=ensure_token_closure,
                cap_budgets=cap_budgets,
                thinking_budget=thinking_budget,
            )
            request_id = processed.request_id
            tracker = self._tracker
            terminal_chunk = None
            token_offset = 0
            try:
                await asyncio.wrap_future(admission)
                processor = OutputProcessor(
                    request_id,
                    self.tokenizer,
                    stop_sequences=list(stop_sequences)
                    if stop_sequences is not None
                    else None,
                    prompt_tokens=len(processed.prompt_ids),
                )
                queue, pending = tracker.subscribe_async(
                    request_id, asyncio.get_running_loop()
                )
                while not processor.finished:
                    events = pending if pending else await queue.get()
                    pending = []
                    for text, stopped, done in self._fold_events(processor, events):
                        if text or stopped or done:
                            chunk = StreamChunk(
                                text=text,
                                delta_token_ids=processor.state.token_ids[
                                    token_offset:
                                ],
                                stopped=stopped,
                            )
                            token_offset = len(processor.state.token_ids)
                            if done:
                                chunk.finish_reason = map_finish_reason(
                                    processor.state.finish_reason
                                )
                                chunk.prompt_tokens = processor.state.prompt_tokens
                                chunk.completion_tokens = len(processor.state.token_ids)
                                chunk.stop_sequence = processor.state.stop_sequence
                                chunk.error_message = processor.state.error_message
                                terminal_chunk = chunk
                                break
                            yield chunk
            finally:
                if admission.cancel() or (
                    admission.done() and admission.exception() is not None
                ):
                    tracker.unregister(request_id)
                else:
                    self._release_requests([request_id])
            if terminal_chunk is not None:
                yield terminal_chunk

        return _agen()

    def _score_pairs(
        self,
        pairs: Sequence[Tuple[Union[str, Sequence[int]], Union[str, Sequence[int]]]],
        *,
        per_token: bool,
    ) -> List[Any]:
        if not pairs:
            return []
        encoded: List[Tuple[List[int], List[int]]] = []
        for prompt, cont in pairs:
            p_ids = (
                encode_one(self.tokenizer, prompt)
                if isinstance(prompt, str)
                else list(prompt)
            )
            c_ids = (
                encode_one(self.tokenizer, cont, add_special_tokens=False)
                if isinstance(cont, str)
                else list(cont)
            )
            encoded.append((p_ids, c_ids))
        chunk = max(1, self._core.max_batch_size)
        results: List[Any] = []
        for start in range(0, len(encoded), chunk):
            results.extend(
                self._core.score(encoded[start : start + chunk], per_token=per_token)
            )
        return results

    def score(
        self,
        pairs: Sequence[Tuple[Union[str, Sequence[int]], Union[str, Sequence[int]]]],
    ) -> List[Optional[float]]:
        """Teacher-forced summed log-probability for each ``(prompt, continuation)`` pair."""
        return self._score_pairs(pairs, per_token=False)

    def score_tokens(
        self,
        pairs: Sequence[Tuple[Union[str, Sequence[int]], Union[str, Sequence[int]]]],
    ) -> List[Optional[List[float]]]:
        """Teacher-forced per-token log-probabilities for each ``(prompt, continuation)`` pair."""
        return self._score_pairs(pairs, per_token=True)

    def _collect_blocking(self, request_ids: List[str]) -> List[str]:
        """Wait for terminal events, then decode each request's tokens once."""
        bulk_decode = getattr(self.tokenizer, "_tokenizer", None) is not None
        deadline = time.monotonic() + _GENERATE_TIMEOUT_S
        try:
            for rid in request_ids:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._tracker.wait(rid, timeout=remaining):
                    completed = sum(
                        1 for r in request_ids if self._tracker.is_finished(r)
                    )
                    raise TimeoutError(
                        f"Generation timeout after {_GENERATE_TIMEOUT_S}s "
                        f"({completed}/{len(request_ids)} completed)"
                    )
            return [
                self._decode_finished(rid, bulk_decode=bulk_decode)
                for rid in request_ids
            ]
        finally:
            self._release_requests(request_ids)

    def _decode_finished(self, rid: str, *, bulk_decode: bool) -> str:
        try:
            events = self._tracker.drain(rid)
            if not bulk_decode:
                return self._fold_text(rid, events)
            token_ids = []
            for event in events:
                if isinstance(event, RequestError):
                    return self._fold_text(rid, events)
                if isinstance(event, TokenDelta):
                    token_ids.append(event.token_id)
            try:
                return self.tokenizer.decode(token_ids, skip_special_tokens=True)
            except TypeError:
                return self.tokenizer.decode(token_ids)
        except Exception as e:
            logger.error("Error decoding request %s: %s", rid, e)
            return f"Error: {e}"

    @staticmethod
    def _fold_events(
        processor: OutputProcessor,
        events: List[Any],
        *,
        log_errors: bool = False,
    ) -> Generator[Tuple[str, bool, bool], None, None]:
        """Push a batch of core events through an OutputProcessor until terminal."""
        for event in events:
            if log_errors and isinstance(event, RequestError):
                logger.error(
                    "request %s failed (%s): %s",
                    event.request_id,
                    event.error_code,
                    event.message,
                )
                break
            text, stopped = processor.push(event)
            yield text, stopped, processor.finished
            if processor.finished:
                break

    def _fold_text(self, request_id: str, events: List[Any]) -> str:
        proc = OutputProcessor(request_id, self.tokenizer)
        return "".join(
            text for text, _, _ in self._fold_events(proc, events, log_errors=True)
        )

    def get_stats(self) -> Dict[str, Any]:
        return self._core.get_stats()

    @property
    def op_selection(self) -> OpSelection:
        return self._core.op_selection

    @property
    def cuda_graph_enabled(self) -> bool:
        return self._core.cuda_graph_enabled

    def shutdown(self) -> None:
        self._core.stop(timeout=10.0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
