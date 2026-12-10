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
from functools import partial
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

from astrai.extension.runtime import OpSelection
from astrai.inference.cache import BlockPool
from astrai.inference.caps import (
    BlockCap,
    LogitCap,
    build_closure_caps,
    discover_tag_pairs,
    lookup_added_token_id,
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
    RequestError,
    SamplingParams,
    TokenDelta,
    map_finish_reason,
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
        if core is None:
            core = EngineLoop(
                model=self.model,
                tokenizer=self.tokenizer,
                max_batch_size=max_batch_size,
                max_seq_len=max_seq_len,
                cache=cache,
                enable_cuda_graph=enable_cuda_graph,
                enable_overlap=enable_overlap,
                generation_config=generation_config,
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

    def _encode_single_tag(self, tag: str, *, required: bool = True) -> Optional[int]:
        ids = self.tokenizer.encode(tag, add_special_tokens=False)
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if len(ids) == 1:
            return int(ids[0])
        if required:
            raise ValueError(f"tag {tag!r} must map to a single token id, got {ids}")
        return None

    def build_block_cap(
        self,
        open_tag: Optional[str],
        close_tag: str,
        *,
        starts_open: bool = False,
        max_tokens: Optional[int] = None,
        max_blocks: Optional[int] = None,
    ) -> BlockCap:
        """Build a :class:`BlockCap` from this engine's tokenizer."""
        close_id = self._encode_single_tag(close_tag, required=True)
        assert close_id is not None
        open_id = (
            self._encode_single_tag(open_tag, required=False)
            if open_tag is not None
            else None
        )
        return BlockCap(
            close_id=close_id,
            open_id=open_id,
            starts_open=starts_open,
            max_tokens=max_tokens,
            max_blocks=max_blocks,
        )

    def build_thinking_cap(
        self,
        *,
        max_thinking_tokens: Optional[int] = None,
        think_start_tag: str = "<think>",
        think_end_tag: str = "</think>",
    ) -> BlockCap:
        """Build a :class:`BlockCap` for ``<think>...</think>`` closure and budget."""
        return self.build_block_cap(
            think_start_tag,
            think_end_tag,
            starts_open=True,
            max_tokens=max_thinking_tokens,
            max_blocks=1,
        )

    def build_tool_call_cap(
        self,
        *,
        max_tool_call_tokens: Optional[int] = None,
        tool_start_tag: str = "<tool_call>",
        tool_end_tag: str = "</tool_call>",
        max_blocks: Optional[int] = None,
    ) -> BlockCap:
        """Build a :class:`BlockCap` for ``<tool_call>...</tool_call>`` closure."""
        return self.build_block_cap(
            tool_start_tag,
            tool_end_tag,
            starts_open=False,
            max_tokens=max_tool_call_tokens,
            max_blocks=max_blocks,
        )

    def build_closure_caps(
        self,
        prompt_ids: Sequence[int],
        *,
        budgets: Optional[Dict[str, int]] = None,
        max_blocks: Optional[Dict[str, Optional[int]]] = None,
    ) -> Tuple[BlockCap, ...]:
        """Auto-build :class:`BlockCap` instances for all paired tags in the tokenizer."""
        return build_closure_caps(
            self._tag_pairs,
            prompt_ids,
            im_start_id=self._im_start_id,
            budgets=budgets,
            max_blocks=max_blocks,
        )

    def _submit_processed(
        self,
        processed: List[ProcessedInput],
        submit,
        *,
        max_tokens: Optional[int],
        sampling: Optional[SamplingParams] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        caps: Optional[Sequence[LogitCap]] = None,
        ensure_token_closure: bool = False,
        cap_budgets: Optional[Dict[str, int]] = None,
        thinking_budget: Optional[int] = None,
        **generation_kwargs,
    ):
        """Register every consumer before admitting the prepared requests."""
        resolved_caps: List[LogitCap] = list(
            caps
            if caps is not None
            else (sampling.caps if sampling is not None else ())
        )
        budgets: Dict[str, int] = dict(cap_budgets or {})
        if thinking_budget is not None:
            budgets.setdefault("think", thinking_budget)
        if ensure_token_closure:
            prompt_ids = processed[0].prompt_ids if processed else ()
            resolved_caps.extend(
                self.build_closure_caps(prompt_ids, budgets=budgets or None)
            )
        elif thinking_budget is not None:
            resolved_caps.append(
                self.build_thinking_cap(max_thinking_tokens=thinking_budget)
            )
        request_ids = [item.request_id for item in processed]
        for request_id in request_ids:
            self._tracker.register(request_id, event_capacity=self._max_seq_len + 1)
        try:
            return submit(
                max_tokens=max_tokens,
                sampling=sampling,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                frequency_penalty=frequency_penalty,
                rep_window=rep_window,
                caps=tuple(resolved_caps) if resolved_caps else None,
                **generation_kwargs,
                request_ids=request_ids,
                prompts_ids=[item.prompt_ids for item in processed],
            )
        except BaseException:
            self._release_requests(request_ids)
            raise

    def _release_requests(self, request_ids: List[str]) -> None:
        """Cancel unfinished core work and always discard frontend bookkeeping."""
        for request_id in request_ids:
            try:
                # Frontend text stops are not core terminal events. Conversely,
                # a terminal already queued by the core needs no extra abort,
                # even if the consumer has not folded that event yet.
                if not self._tracker.is_finished(request_id):
                    self._core.cancel_request(request_id)
            except Exception:
                logger.exception("request cancellation failed for %s", request_id)
            finally:
                self._tracker.unregister(request_id)

    def generate(
        self,
        prompt: Union[str, List[str]],
        stream: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        **generation_kwargs,
    ) -> Union[Generator, str, List[str]]:
        is_batch = isinstance(prompt, list)
        prompts = prompt if is_batch else [prompt]

        if max_tokens is not None and max_tokens <= 0:
            if stream:
                return iter(())
            results = [""] * len(prompts)
            return results if is_batch else results[0]

        return self._generate(
            prompts,
            is_batch,
            stream,
            max_tokens,
            temperature,
            top_p,
            top_k,
            frequency_penalty,
            rep_window,
            **generation_kwargs,
        )

    def score(
        self,
        prompt: Union[str, List[int], List[Union[str, List[int]]]],
        continuation: Union[str, List[int], List[Union[str, List[int]]]],
        per_token: bool = False,
    ) -> Union[float, None, List[Any]]:
        """Teacher-forced log-probability of ``continuation`` given ``prompt``.

        The engine's entry point for log-likelihood metrics.  Nothing is
        sampled: the sequence is prefilled as ``prompt + continuation`` and
        only the continuation's own tokens are scored, projected at exactly
        the positions that predict them.  Callers therefore never build an
        attention mask -- a 2-D one used to switch causality off here.

        Strings are tokenized the way the eval scripts tokenize a scored pair:
        the prompt keeps its special tokens, the continuation does not.  Pass
        token ids to control the boundary exactly (tokenizing a pair jointly
        can differ from tokenizing the two sides).

        Args:
            prompt: one context, or a list of contexts.
            continuation: the matching continuation(s).
            per_token: return per-token log-probabilities instead of the sum.

        Returns:
            A ``float`` for a single pair, or a list for a batch.  ``None``
            marks a pair that cannot be scored (empty side, or the sequence
            reaching the engine's ``max_seq_len``).

        Note:
            Synchronous and not re-entrant: like rollout batch execution it drives the
            executor on the calling thread, so do not overlap it with
            generation on the same engine.
        """

        # A list of ints is one prompt given as token ids; a list of strings or
        # of id-lists is a batch.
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

        # The executor holds max_batch_size worth of fixed-shape buffers, so
        # split a long batch here rather than failing deep in the executor.
        chunk = max(1, self._core.max_batch_size)
        results: List[Any] = []
        for start in range(0, len(prompts), chunk):
            results.extend(
                self._core.score_ids(
                    prompts[start : start + chunk],
                    conts[start : start + chunk],
                    per_token=per_token,
                )
            )
        return results if is_batch else results[0]

    def generate_async(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        **generation_kwargs,
    ) -> AsyncGenerator[str, None]:
        chunks = self.generate_events(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=frequency_penalty,
            rep_window=rep_window,
            **generation_kwargs,
        )

        async def _agen():
            try:
                async for chunk in chunks:
                    if chunk.text:
                        yield chunk.text
            finally:
                await chunks.aclose()

        return _agen()

    @staticmethod
    def _set_terminal_chunk(chunk: StreamChunk, processor: OutputProcessor) -> None:
        chunk.finish_reason = map_finish_reason(processor.state.finish_reason)
        chunk.prompt_tokens = processor.state.prompt_tokens
        chunk.completion_tokens = len(processor.state.token_ids)
        chunk.stop_sequence = processor.state.stop_sequence

    def generate_events(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: float = 0.0,
        rep_window: int = 64,
        stop_sequences: Optional[List[str]] = None,
        **generation_kwargs,
    ) -> AsyncGenerator["StreamChunk", None]:
        """Async generation yielding structured chunks (vLLM OutputProcessor).

        Each chunk carries the incremental ``text`` plus the running token
        id delta and, on the final chunk, the request usage and mapped
        ``finish_reason``.  Protocol adapters consume this instead of
        re-tokenizing text to count tokens.
        """

        async def _agen():
            processed = self._input_processor.process(prompt)
            admission = self._submit_processed(
                [processed],
                self._core.enqueue_requests,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                frequency_penalty=frequency_penalty,
                rep_window=rep_window,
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
                                self._set_terminal_chunk(chunk, processor)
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
            # Release before yielding the terminal chunk: callers may pause or
            # stop iteration here without resuming the generator again.
            if terminal_chunk is not None:
                yield terminal_chunk

        return _agen()

    def _collect_blocking(
        self, request_ids: List[str], is_batch: bool
    ) -> Union[str, List[str]]:
        """Wait for terminal events, then decode each request's tokens once."""
        bulk_decode = getattr(self.tokenizer, "_tokenizer", None) is not None
        return self._collect_blocking_events(request_ids, is_batch, bulk_decode)

    def _collect_blocking_events(
        self, request_ids: List[str], is_batch: bool, bulk_decode: bool
    ) -> Union[str, List[str]]:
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

            results = [""] * len(request_ids)
            for idx, rid in enumerate(request_ids):
                try:
                    events = self._tracker.drain(rid)
                    if not bulk_decode:
                        results[idx] = self._fold_events_incrementally(rid, events)
                        continue

                    token_ids = []
                    for event in events:
                        if isinstance(event, RequestError):
                            results[idx] = self._fold_events_incrementally(rid, events)
                            break
                        if isinstance(event, TokenDelta):
                            token_ids.append(event.token_id)
                    else:
                        try:
                            results[idx] = self.tokenizer.decode(
                                token_ids, skip_special_tokens=True
                            )
                        except Exception:
                            logger.exception("bulk output decode failed for %s", rid)
                            results[idx] = self._fold_events_incrementally(rid, events)
                except Exception:
                    logger.exception("output fold failed for %s", rid)
            return results if is_batch else results[0]
        finally:
            self._release_requests(request_ids)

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

    def _fold_events_incrementally(self, request_id: str, events: List[Any]) -> str:
        proc = OutputProcessor(request_id, self.tokenizer)
        return "".join(
            text for text, _, _ in self._fold_events(proc, events, log_errors=True)
        )

    def _generate(
        self,
        prompts: List[str],
        is_batch: bool,
        stream: bool,
        max_tokens: Optional[int],
        temperature: float,
        top_p: float,
        top_k: int,
        frequency_penalty: float,
        rep_window: int,
        **generation_kwargs,
    ) -> Union[Generator, str, List[str]]:
        n = len(prompts)
        # One batched tokenize on the caller's thread, ids minted up front;
        # the scheduler receives the same ids so events can never precede
        # their consumer.  Queues are sized for the longest possible
        # generation: the non-streaming fold runs once, at completion, so
        # each request's events accumulate until then.
        processed = self._input_processor.process_batch(prompts)
        request_ids = [item.request_id for item in processed]

        submit = partial(
            self._submit_processed,
            processed,
            self._core.add_requests,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            frequency_penalty=frequency_penalty,
            rep_window=rep_window,
            **generation_kwargs,
        )

        if not stream:
            submit()
            return self._collect_blocking(request_ids, is_batch)

        def gen():
            submit()
            try:
                remaining = n
                finished = [False] * n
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

    def get_stats(self) -> Dict[str, Any]:
        return self._core.get_stats()

    @property
    def op_selection(self) -> OpSelection:
        return self._core.op_selection

    @property
    def cuda_graph_enabled(self) -> bool:
        return self._core.cuda_graph_enabled

    def shutdown(self):
        self._core.stop()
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
    """Composition root for inference assembly.

    Loads model and tokenizer from *param_path*, or accepts preloaded
    objects, places the model, and returns a started InferenceEngine.
    Extra *engine_kwargs* (cache, enable_cuda_graph, enable_overlap)
    pass through to InferenceEngine. Placement parts left as None are skipped.
    """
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
