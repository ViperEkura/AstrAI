"""Unified inference engine for continuous batching (vLLM-style frontend).

The engine is the frontend layer: it owns input processing (tokenization,
request-id minting), output processing (detokenization, stop handling,
usage) and the request tracker that bridges the scheduler's output events
to consumers.  The scheduler loop itself only emits token ids and terminal
facts — it never renders text and never runs consumer code.
"""

import asyncio
import gc
import logging
import time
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
    LogitCap,
    discover_tag_pairs,
    lookup_added_token_id,
    resolve_closure_caps,
)
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import encode_one
from astrai.inference.engine.processor import (
    InputProcessor,
    OutputProcessor,
    ProcessedInput,
)
from astrai.inference.engine.tracker import (
    RequestTracker,
    StreamChunk,
)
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


class InferenceEngine:
    """Unified inference engine backed by continuous-batching scheduler."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        max_batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        cache: Optional[BlockPool] = None,
        enable_cuda_graph: bool = True,
        enable_overlap: bool = True,
        core: Optional[EngineLoop] = None,
        generation_config=None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self._generation_config = normalize_hf_generation_config(
            generation_config
            if generation_config is not None
            else getattr(model, "generation_config", None)
        )
        default_eos = normalize_eos_token_ids(
            self._generation_config.get("eos_token_id")
        )
        if core is None:
            core = EngineLoop(
                model=self.model,
                config=EngineConfig(
                    max_batch_size=max_batch_size,
                    max_seq_len=max_seq_len,
                    enable_cuda_graph=enable_cuda_graph,
                    enable_overlap=enable_overlap,
                ),
                cache=cache,
                default_eos_ids=default_eos,
            )
        self._core = core
        self._tracker = RequestTracker()
        self._core.set_event_sink(self._tracker)
        self._max_seq_len = int(core.max_seq_len)
        self._input_processor = InputProcessor(tokenizer, self._max_seq_len)
        self._tag_pairs = discover_tag_pairs(tokenizer)
        self._im_start_id = lookup_added_token_id(tokenizer, "<|im_start|>")

        self._core.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False

    def _resolve_caps(
        self,
        processed: List[ProcessedInput],
        *,
        sampling: Optional[SamplingParams] = None,
        caps: Optional[Sequence[LogitCap]] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
    ) -> Optional[Tuple[LogitCap, ...]]:
        resolved: List[LogitCap] = list(
            caps
            if caps is not None
            else (sampling.caps if sampling is not None else ())
        )
        prompt_ids = processed[0].prompt_ids if processed else ()
        resolved.extend(
            resolve_closure_caps(
                self._tag_pairs,
                prompt_ids,
                im_start_id=self._im_start_id,
                ensure_token_closure=ensure_token_closure,
                thinking_budget=thinking_budget,
                cap_budgets=cap_budgets,
            )
        )
        return tuple(resolved) if resolved else None

    def _build_specs(
        self,
        processed: List[ProcessedInput],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        caps: Optional[Sequence[LogitCap]] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        do_sample: Optional[bool] = None,
        max_new_tokens: Optional[int] = None,
        max_length: Optional[int] = None,
        generation_config: Optional[Dict] = None,
        **generation_kwargs,
    ) -> List[RequestSpec]:
        unknown = generation_kwargs.keys() - {
            "eos_token_id",
            "num_beams",
            "num_return_sequences",
            "repetition_penalty",
            "min_length",
            "min_new_tokens",
            "stop_strings",
        }
        if unknown:
            raise TypeError(f"Unexpected generation parameters: {sorted(unknown)}")
        overrides = normalize_hf_generation_config(generation_config)
        if sampling is not None:
            overrides.setdefault("temperature", sampling.temperature)
            overrides.setdefault("top_p", sampling.top_p)
            overrides.setdefault("top_k", sampling.top_k)
            if do_sample is None and "do_sample" not in overrides:
                overrides["do_sample"] = sampling.temperature > 0
            frequency_penalty = sampling.frequency_penalty
            rep_window = sampling.rep_window
        seed = sampling.seed if sampling is not None else None
        base_caps: List[LogitCap] = list(
            caps
            if caps is not None
            else (sampling.caps if sampling is not None else ())
        )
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
        overrides.update(generation_kwargs)
        specs: List[RequestSpec] = []
        for item in processed:
            params = resolve_generation_parameters(
                self._generation_config,
                overrides,
                len(item.prompt_ids),
                self._max_seq_len,
            )
            item_caps = tuple(
                [
                    *base_caps,
                    *resolve_closure_caps(
                        self._tag_pairs,
                        item.prompt_ids,
                        im_start_id=self._im_start_id,
                        ensure_token_closure=ensure_token_closure,
                        thinking_budget=thinking_budget,
                        cap_budgets=cap_budgets,
                    ),
                ]
            )
            specs.append(
                RequestSpec(
                    prompt_ids=tuple(item.prompt_ids),
                    max_tokens=params["max_tokens"],
                    sampling=SamplingParams(
                        temperature=params["temperature"],
                        top_p=params["top_p"],
                        top_k=params["top_k"],
                        frequency_penalty=frequency_penalty,
                        rep_window=rep_window,
                        seed=seed,
                        caps=item_caps,
                    ),
                    request_id=item.request_id,
                    eos_token_ids=frozenset(params["eos_token_ids"]),
                )
            )
        return specs

    def _submit_processed(
        self,
        processed: List[ProcessedInput],
        *,
        sampling: Optional[SamplingParams] = None,
        max_tokens: Optional[int] = None,
        caps: Optional[Sequence[LogitCap]] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
        **generation_kwargs,
    ):
        """Register every consumer before admitting the prepared requests."""
        specs = self._build_specs(
            processed,
            sampling=sampling,
            max_tokens=max_tokens,
            caps=caps,
            ensure_token_closure=ensure_token_closure,
            cap_budgets=cap_budgets,
            thinking_budget=thinking_budget,
            **generation_kwargs,
        )
        request_ids = [item.request_id for item in processed]
        for request_id in request_ids:
            self._tracker.register(request_id, event_capacity=self._max_seq_len + 1)
        try:
            return self._core.submit(specs)
        except BaseException:
            self._release_requests(request_ids)
            raise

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
        prompt: Union[str, List[str]],
        sampling: Optional[SamplingParams] = None,
        *,
        stream: bool = False,
        max_tokens: Optional[int] = None,
        **generation_kwargs,
    ) -> Union[Generator, str, List[str]]:
        """Generate text synchronously (or stream chunks) for one or more prompts."""
        is_batch = isinstance(prompt, list)
        prompts = prompt if is_batch else [prompt]

        if max_tokens is not None and max_tokens <= 0:
            if stream:
                return iter(())
            return [""] * len(prompts) if is_batch else ""

        processed = self._input_processor.process_batch(prompts)
        request_ids = [item.request_id for item in processed]

        def submit_sync():
            admission = self._submit_processed(
                processed,
                sampling=sampling,
                max_tokens=max_tokens,
                **generation_kwargs,
            )
            try:
                admission.result(timeout=_GENERATE_TIMEOUT_S)
            except BaseException:
                if admission.cancel() or (
                    admission.done() and admission.exception() is not None
                ):
                    for rid in request_ids:
                        self._tracker.unregister(rid)
                else:
                    self._release_requests(request_ids)
                raise

        if not stream:
            submit_sync()
            return self._collect_blocking(request_ids, is_batch)

        def gen():
            submit_sync()
            try:
                remaining = len(prompts)
                finished = [False] * remaining
                idx_of = {rid: i for i, rid in enumerate(request_ids)}
                processors = {
                    rid: OutputProcessor(rid, self.tokenizer) for rid in request_ids
                }
                while remaining > 0:
                    progressed = False
                    for rid in request_ids:
                        if finished[idx_of[rid]]:
                            continue
                        proc = processors[rid]
                        for text, _, done in self._fold_events(
                            proc, self._tracker.drain(rid)
                        ):
                            progressed = True
                            if text:
                                yield (idx_of[rid], text) if is_batch else text
                            if done:
                                finished[idx_of[rid]] = True
                                remaining -= 1
                    if remaining > 0 and not progressed:
                        self._tracker.wait_for_events(
                            [rid for rid in request_ids if not finished[idx_of[rid]]]
                        )
            finally:
                self._release_requests(request_ids)

        return gen()

    def generate_completed(
        self,
        prompts: Sequence[str],
        sampling: Optional[SamplingParams] = None,
        *,
        max_tokens: Optional[int] = None,
        max_in_flight: Optional[int] = None,
        idle_timeout: float = _GENERATE_TIMEOUT_S,
        **generation_kwargs,
    ) -> Generator[Tuple[int, str], None, None]:
        """Continuously feed prompts through a sliding window, yielding ``(index, text)`` as each completes."""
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
            chunk = list(prompts[next_idx:end])
            processed = self._input_processor.process_batch(chunk)
            admission = self._submit_processed(
                processed,
                sampling=sampling,
                max_tokens=max_tokens,
                **generation_kwargs,
            )
            try:
                admission.result(timeout=idle_timeout)
            except BaseException:
                if admission.cancel() or (
                    admission.done() and admission.exception() is not None
                ):
                    for item in processed:
                        self._tracker.unregister(item.request_id)
                else:
                    self._release_requests([item.request_id for item in processed])
                raise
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
                # Refill freed slots before yielding so the GPU stays saturated
                # while consumer callbacks / disk flushes execute.
                refill()
                yield from completed
        finally:
            if active:
                self._release_requests(list(active))

    def generate_events(
        self,
        prompt: str,
        sampling: Optional[SamplingParams] = None,
        *,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        **generation_kwargs,
    ) -> AsyncGenerator["StreamChunk", None]:
        """Async generation yielding structured chunks (vLLM OutputProcessor)."""

        async def _agen():
            processed = self._input_processor.process(prompt)
            admission = self._submit_processed(
                [processed],
                sampling=sampling,
                max_tokens=max_tokens,
                **generation_kwargs,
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
                    stop_sequences=stop_sequences,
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

    def score(
        self,
        prompt: Union[str, List[int], List[Union[str, List[int]]]],
        continuation: Union[str, List[int], List[Union[str, List[int]]]],
        per_token: bool = False,
    ) -> Union[float, None, List[Any]]:
        """Teacher-forced log-probability of ``continuation`` given ``prompt``."""

        def _is_batch(side) -> bool:
            return isinstance(side, list) and (
                not side or isinstance(side[0], (str, list))
            )

        is_batch = _is_batch(prompt)
        if is_batch != _is_batch(continuation):
            raise ValueError(
                "prompt and continuation must both be single or both batches"
            )
        if is_batch and len(prompt) != len(continuation):
            raise ValueError("prompt and continuation batches must have equal length")
        if not is_batch:
            prompt, continuation = [prompt], [continuation]

        def _ids(side) -> List[int]:
            return (
                encode_one(self.tokenizer, side)
                if isinstance(side, str)
                else list(side)
            )

        def _cont_ids(side) -> List[int]:
            return (
                encode_one(self.tokenizer, side, add_special_tokens=False)
                if isinstance(side, str)
                else list(side)
            )

        prompts = [_ids(p) for p in prompt]
        conts = [_cont_ids(c) for c in continuation]
        chunk = max(1, self._core.max_batch_size)
        results: List[Any] = []
        for start in range(0, len(prompts), chunk):
            results.extend(
                self._core.score(
                    list(
                        zip(
                            prompts[start : start + chunk], conts[start : start + chunk]
                        )
                    ),
                    per_token=per_token,
                )
            )
        return results if is_batch else results[0]

    def _collect_blocking(
        self, request_ids: List[str], is_batch: bool
    ) -> Union[str, List[str]]:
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

            results = [
                self._decode_finished(rid, bulk_decode=bulk_decode)
                for rid in request_ids
            ]
            return results if is_batch else results[0]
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
            except Exception:
                logger.exception("bulk output decode failed for %s", rid)
                return self._fold_text(rid, events)
        except Exception:
            logger.exception("output fold failed for %s", rid)
            return ""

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

    def shutdown(self):
        self._core.stop(timeout=10.0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def build_engine(
    param_path: Optional[Union[str, Path]] = None,
    *,
    model: Optional[nn.Module] = None,
    tokenizer: Optional[AutoTokenizer] = None,
    device: Optional[str] = "cuda",
    dtype: Optional[torch.dtype] = torch.bfloat16,
    max_batch_size: int = 1,
    max_seq_len: Optional[int] = None,
    **engine_kwargs: Any,
) -> InferenceEngine:
    """Composition root for inference assembly."""
    if param_path is not None:
        if model is not None or tokenizer is not None:
            raise ValueError("pass either param_path or model+tokenizer, not both")
        path = Path(param_path)
        if not path.exists():
            raise FileNotFoundError(f"Parameter directory not found: {path}")
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path)
    elif model is None or tokenizer is None:
        raise ValueError("build_engine requires param_path or both model and tokenizer")

    placement: Dict[str, Any] = {}
    if device is not None:
        placement["device"] = device
    if dtype is not None:
        placement["dtype"] = dtype
    if placement:
        model.to(**placement)
        logger.info(
            f"Model placed on {placement.get('device')} "
            f"with dtype {placement.get('dtype')}"
        )

    return InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        **engine_kwargs,
    )
