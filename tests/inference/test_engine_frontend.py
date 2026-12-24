import asyncio
import threading
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import pytest
import torch

from astrai.inference.core.loop import EngineLoop
from astrai.inference.engine.engine import InferenceEngine
from astrai.inference.types import (
    FINISH_CANCELLED,
    FINISH_LENGTH,
    FINISH_STOP_TOKEN,
    EngineConfig,
    RequestError,
    RequestFinished,
    SamplingParams,
    TokenDelta,
)
from astrai.model.autoregressive_lm import AutoRegressiveLM
from tests.support.models import make_model, make_rollout_config
from tests.support.tokenizers import FakeTokenizer


class _CharacterDecoder:
    """Deterministic CPU decoder for frontend lifecycle tests."""

    def __init__(self, tokenizer):
        pass

    def push(self, token_id):
        return chr(token_id) if token_id > 2 else ""


@pytest.fixture
def event_engine(monkeypatch):
    monkeypatch.setattr(
        "astrai.inference.engine.processor.StreamDecoder", _CharacterDecoder
    )
    with patch("astrai.inference.engine.engine.EngineLoop") as core_cls:
        core_cls.return_value.max_seq_len = 32
        engine = InferenceEngine(
            MagicMock(), FakeTokenizer(), config=EngineConfig(max_seq_len=32)
        )
    engine._core = MagicMock()
    engine._core.cancel.side_effect = lambda rid: (
        engine._tracker([RequestFinished(rid, FINISH_CANCELLED)]) or True
    )
    _emit_on_submission(engine)
    yield engine
    assert not engine._tracker._requests


def _emit_on_submission(engine, text="", reason=None, error=False):
    def emit(rid, prompt_ids):
        events = [TokenDelta(rid, ord(char), i + 1) for i, char in enumerate(text)]
        if error:
            events.append(RequestError(rid, "test", "failed"))
        elif reason is not None:
            events.append(RequestFinished(rid, reason, len(prompt_ids), len(text)))
        engine._tracker(events)

    def submit(specs):
        reply = Future()
        ids = []
        for spec in specs:
            emit(spec.request_id, spec.prompt_ids)
            ids.append(spec.request_id)
        reply.set_result(ids)
        return reply

    engine._core.submit.side_effect = submit


def _collect_async(stream):
    async def collect():
        return [chunk async for chunk in stream]

    return asyncio.run(asyncio.wait_for(collect(), timeout=2))


@pytest.mark.parametrize(
    ("text", "stop"), [("ab!ignored", "!"), ("abENDignored", "END")]
)
def test_stream_text_stop_aborts_before_yielding_final(event_engine, text, stop):
    engine = event_engine
    _emit_on_submission(engine, text)
    prompt = "p" * 40  # Usage must reflect the actual, left-truncated prompt.

    async def consume():
        stream = engine.stream(prompt, stop_sequences=[stop])
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
            if chunk.is_final:
                engine._core.cancel.assert_called_once()
                assert not engine._tracker._requests
                break
        return chunks

    chunks = asyncio.run(asyncio.wait_for(consume(), timeout=2))
    assert "".join(chunk.text for chunk in chunks) == "ab"
    assert chunks[-1].stopped is True
    assert chunks[-1].stop_sequence == stop
    assert chunks[-1].finish_reason == "stop"
    # Left-truncation reserves the default generation budget as headroom.
    budget = engine._truncation_budget(None)
    assert chunks[-1].prompt_tokens == max(1, 32 - min(budget, 31))
    assert chunks[-1].completion_tokens == 2 + len(stop)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [(FINISH_STOP_TOKEN, "stop"), (FINISH_LENGTH, "length")],
)
def test_stream_core_terminal_flushes_tail_without_abort(
    event_engine, reason, expected
):
    _emit_on_submission(event_engine, "abEN", reason)
    chunks = _collect_async(event_engine.stream("hi", stop_sequences=["END"]))
    assert "".join(chunk.text for chunk in chunks) == "abEN"
    assert chunks[-1].stopped is False
    assert chunks[-1].finish_reason == expected
    assert chunks[-1].prompt_tokens == 2
    assert chunks[-1].completion_tokens == 4
    event_engine._core.cancel.assert_not_called()


def test_stream_stop_after_core_terminal_needs_no_abort(event_engine):
    _emit_on_submission(event_engine, "ab!", FINISH_LENGTH)
    chunks = _collect_async(event_engine.stream("hi", stop_sequences=["!"]))
    assert "".join(chunk.text for chunk in chunks) == "ab"
    assert chunks[-1].stopped is True
    assert chunks[-1].stop_sequence == "!"
    event_engine._core.cancel.assert_not_called()


@pytest.mark.parametrize("exit_kind", ["close", "exception", "cancel"])
def test_async_consumer_exit_cancels_and_releases(event_engine, exit_kind):
    _emit_on_submission(event_engine, "a")

    async def consume():
        stream = event_engine.stream("hi")
        first = await anext(stream)
        assert first.text == "a"
        if exit_kind == "close":
            await stream.aclose()
            return
        if exit_kind == "exception":
            with pytest.raises(RuntimeError, match="consumer failed"):
                await stream.athrow(RuntimeError("consumer failed"))
            return
        task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await stream.aclose()

    asyncio.run(asyncio.wait_for(consume(), timeout=2))
    event_engine._core.cancel.assert_called_once()


def test_async_close_after_core_terminal_is_not_cancelled(event_engine):
    _emit_on_submission(event_engine, "abc", FINISH_LENGTH)

    async def consume():
        stream = event_engine.stream("hi")
        await anext(stream)
        await stream.aclose()

    asyncio.run(asyncio.wait_for(consume(), timeout=2))
    event_engine._core.cancel.assert_not_called()


def test_unstarted_async_stream_does_not_submit_or_leak(event_engine):
    async def close_unstarted():
        await event_engine.stream("hi").aclose()

    asyncio.run(asyncio.wait_for(close_unstarted(), timeout=2))
    event_engine._core.submit.assert_not_called()
    event_engine._core.cancel.assert_not_called()


def test_async_submission_preserves_scalar_only_tokenizer(event_engine, monkeypatch):
    def encode(prompt, *, add_special_tokens):
        assert prompt == "hi" and add_special_tokens is True
        return [[10, 11]]

    encode = MagicMock(side_effect=encode)
    monkeypatch.setattr(event_engine.tokenizer, "encode", encode)
    _emit_on_submission(event_engine, reason=FINISH_LENGTH)

    _collect_async(
        event_engine.stream("hi", sampling=SamplingParams(temperature=0.7, top_k=3))
    )

    encode.assert_called_once_with("hi", add_special_tokens=True)
    event_engine._core.submit.assert_called_once()
    specs = event_engine._core.submit.call_args.args[0]
    assert len(specs) == 1
    assert specs[0].prompt_ids == (10, 11)
    assert specs[0].sampling.temperature == 0.7 and specs[0].sampling.top_k == 3


@pytest.mark.parametrize("method", ["generate", "stream"])
def test_request_error_terminates_every_frontend_path(
    event_engine, monkeypatch, method
):
    _emit_on_submission(event_engine, "ab", error=True)
    original_wait = event_engine._tracker.wait

    def wait(rid, timeout=None):
        assert event_engine._tracker.is_finished(rid), "unexpected wait for terminal"
        return original_wait(rid, timeout=timeout)

    monkeypatch.setattr(event_engine._tracker, "wait", wait)
    if method == "generate":
        assert event_engine.generate(["hi"]) == ["ab"]
    else:
        chunks = _collect_async(event_engine.stream("hi"))
        assert "".join(chunk.text for chunk in chunks) == "ab"
        assert chunks[-1].finish_reason == "aborted"
        assert chunks[-1].prompt_tokens == 2
        assert chunks[-1].completion_tokens == 2
    event_engine._core.cancel.assert_not_called()


@pytest.mark.parametrize("max_tokens", [0, -1, None])
@pytest.mark.parametrize("method", ["generate", "stream"])
def test_zero_token_terminal_does_not_wait_for_token_delta(
    event_engine, max_tokens, method
):
    _emit_on_submission(event_engine, reason=FINISH_LENGTH)
    prompt = "p" * 32 if max_tokens is None else "hi"
    if method == "generate":
        assert event_engine.generate([prompt], max_tokens=max_tokens) == [""]
        if max_tokens is not None:
            event_engine._core.submit.assert_not_called()
    else:
        chunks = _collect_async(event_engine.stream(prompt, max_tokens=max_tokens))
        assert len(chunks) == 1
        assert chunks[0].text == ""
        assert chunks[0].finish_reason == "length"
        expected_prompt_tokens = (
            max(1, 32 - min(event_engine._truncation_budget(None), 31))
            if max_tokens is None
            else len(prompt)
        )
        assert chunks[0].prompt_tokens == expected_prompt_tokens
        assert chunks[0].completion_tokens == 0
    event_engine._core.cancel.assert_not_called()


def test_truncated_prompt_reserves_headroom(event_engine):
    overlong = "p" * 40
    budget = event_engine._truncation_budget(None)
    processed = event_engine._input_processor.process(overlong, max_tokens=budget)
    specs = event_engine._build_specs([processed], max_tokens=None)
    assert len(specs[0].prompt_ids) == max(1, 32 - min(budget, 31))
    assert specs[0].max_tokens is not None and specs[0].max_tokens > 0
    assert len(specs[0].prompt_ids) + specs[0].max_tokens <= 32

    # Exact-window prompts also truncate when a positive budget is requested.
    exact = event_engine._input_processor.process("p" * 32, max_tokens=4)
    exact_specs = event_engine._build_specs([exact], max_tokens=4)
    assert len(exact_specs[0].prompt_ids) == 28
    assert exact_specs[0].max_tokens == 4


def test_non_streaming_still_bulk_decodes_once_without_helper_threads(
    event_engine, monkeypatch
):
    _emit_on_submission(event_engine, "abc", FINISH_LENGTH)
    event_engine.tokenizer._tokenizer = object()
    event_engine.tokenizer.decode = MagicMock(wraps=event_engine.tokenizer.decode)
    monkeypatch.setattr(
        "astrai.inference.engine.engine.OutputProcessor",
        MagicMock(side_effect=AssertionError("incremental fold used")),
    )
    monkeypatch.setattr(
        threading,
        "Thread",
        MagicMock(side_effect=AssertionError("helper thread started")),
    )
    assert event_engine.generate(["hi", "there"]) == ["abc", "abc"]
    assert event_engine.tokenizer.decode.call_count == 2
    event_engine._core.cancel.assert_not_called()


def test_blocking_timeout_cancels_only_unfinished_requests(event_engine, monkeypatch):
    def submit(specs):
        event_engine._tracker(
            [RequestFinished(specs[0].request_id, FINISH_LENGTH, 2, 0)]
        )
        reply = Future()
        reply.set_result([s.request_id for s in specs])
        return reply

    event_engine._core.submit.side_effect = submit
    monkeypatch.setattr("astrai.inference.engine.engine._GENERATE_TIMEOUT_S", 0.01)
    with pytest.raises(TimeoutError, match="1/2 completed"):
        event_engine.generate(["hi", "there"])
    request_ids = [s.request_id for s in event_engine._core.submit.call_args.args[0]]
    event_engine._core.cancel.assert_called_once_with(request_ids[1])


def test_blocking_wait_exception_cancels_and_releases_batch(event_engine, monkeypatch):
    monkeypatch.setattr(
        event_engine._tracker, "wait", MagicMock(side_effect=KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        event_engine.generate(["hi", "there"])
    assert event_engine._core.cancel.call_count == 2


@pytest.mark.parametrize("method", ["generate", "stream"])
def test_submission_failure_releases_frontend_state(event_engine, method):
    event_engine._core.submit.side_effect = RuntimeError("submit failed")
    with pytest.raises(RuntimeError, match="submit failed"):
        if method == "generate":
            event_engine.generate(["hi"])
        else:
            _collect_async(event_engine.stream("hi"))
    event_engine._core.cancel.assert_called_once()


def test_batch_submission_failure_releases_all_registered_consumers(event_engine):
    def submit(specs):
        request_ids = [s.request_id for s in specs]
        assert set(request_ids) == set(event_engine._tracker._requests)
        event_engine._tracker([RequestFinished(request_ids[0], FINISH_LENGTH)])
        raise RuntimeError("submit failed after first completion")

    event_engine._core.submit.side_effect = submit
    with pytest.raises(RuntimeError, match="submit failed"):
        event_engine.generate(["first", "second"])

    request_ids = [s.request_id for s in event_engine._core.submit.call_args.args[0]]
    event_engine._core.cancel.assert_called_once_with(request_ids[1])


def test_output_fold_exception_cancels_and_releases_stream(event_engine, monkeypatch):
    _emit_on_submission(event_engine, "a")
    monkeypatch.setattr(
        "astrai.inference.engine.engine.OutputProcessor.push",
        MagicMock(side_effect=RuntimeError("fold failed")),
    )
    with pytest.raises(RuntimeError, match="fold failed"):
        _collect_async(event_engine.stream("hi"))
    event_engine._core.cancel.assert_called_once()


def test_async_backlog_is_bounded_for_full_context_without_token_loss(event_engine):
    event_engine._max_seq_len = 5000
    _emit_on_submission(event_engine, "a" * 4500, FINISH_LENGTH)
    chunks = _collect_async(event_engine.stream("hi"))
    assert "".join(chunk.text for chunk in chunks) == "a" * 4500
    assert chunks[-1].completion_tokens == 4500
    event_engine._core.cancel.assert_not_called()


def test_cancellation_before_first_token_releases_request(event_engine):
    async def consume():
        stream = event_engine.stream("hi")
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        event_engine._core.submit.assert_called_once()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await stream.aclose()

    asyncio.run(asyncio.wait_for(consume(), timeout=2))
    event_engine._core.cancel.assert_called_once()


@pytest.mark.parametrize("method", ["generate", "stream"])
@pytest.mark.parametrize("full_prompt", [False, True])
def test_real_cpu_engine_zero_output_boundaries(monkeypatch, method, full_prompt):
    model, _ = make_model("cpu", max_position_embeddings=16)
    monkeypatch.setattr("astrai.inference.engine.engine._GENERATE_TIMEOUT_S", 2)
    with InferenceEngine.from_model(
        model,
        FakeTokenizer(),
        config=EngineConfig(max_seq_len=16, max_batch_size=1, enable_cuda_graph=False),
    ) as engine:
        original_wait = engine._tracker.wait
        waits = 0

        def bounded_wait(rid, timeout=None):
            nonlocal waits
            waits += 1
            assert waits < 40, "zero-output stream waited without a terminal"
            return original_wait(rid, timeout=timeout)

        monkeypatch.setattr(engine._tracker, "wait", bounded_wait)
        engine._core.cancel = MagicMock(wraps=engine._core.cancel)
        prompt, max_tokens = ("p" * 32, None) if full_prompt else ("hi", 0)
        if method == "generate":
            result = engine.generate([prompt], max_tokens=max_tokens)[0]
            if full_prompt:
                assert result != ""
            else:
                assert result == ""
        else:
            chunks = _collect_async(engine.stream(prompt, max_tokens=max_tokens))
            if full_prompt:
                # 1 prompt token + 15 reserved generation tokens.
                assert chunks[-1].prompt_tokens == 1
                assert chunks[-1].completion_tokens == 15
                assert chunks[-1].finish_reason == "length"
            else:
                assert len(chunks) == 1
                assert chunks[0].text == ""
                assert chunks[0].finish_reason == "length"
                assert chunks[0].prompt_tokens == 2
                assert chunks[0].completion_tokens == 0
        engine._core.cancel.assert_not_called()
        assert not engine._tracker._requests


@pytest.mark.parametrize("error", [False, True])
def test_stream_deltas_keep_tokens_with_delayed_or_empty_text(
    event_engine, monkeypatch, error
):
    decoder = MagicMock()
    decoder.push.side_effect = ["", "ab", ""]
    monkeypatch.setattr(
        "astrai.inference.engine.processor.StreamDecoder", lambda tokenizer: decoder
    )
    _emit_on_submission(event_engine, "abc", FINISH_LENGTH, error=error)
    chunks = _collect_async(event_engine.stream("hi"))
    assert [chunk.text for chunk in chunks] == ["ab", ""]
    assert [chunk.delta_token_ids for chunk in chunks] == [[97, 98], [99]]
    assert chunks[-1].completion_tokens == 3
    assert chunks[-1].finish_reason == ("aborted" if error else "length")


def test_engine_factories_and_validation(event_engine):
    with pytest.raises(TypeError, match="sequence of strings"):
        event_engine.generate("bare string")
    with pytest.raises(TypeError, match="sequence of strings"):
        list(event_engine.generate_completed("bare string"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        InferenceEngine.from_path("/nonexistent-dir-xyz")
    assert (
        SamplingParams.from_hf({"do_sample": False, "temperature": 0.9}).temperature
        == 0.0
    )
    assert SamplingParams.from_hf(
        {"do_sample": True, "temperature": 0.7, "top_k": 12}
    ) == (SamplingParams(temperature=0.7, top_p=1.0, top_k=12))


@pytest.mark.parametrize("frontend_limit", [None, 2, 16])
def test_injected_core_controls_prompt_truncation_and_usage(frontend_limit):
    model, _ = make_model("cpu", max_position_embeddings=64)
    tokenizer = FakeTokenizer()
    core = EngineLoop(
        model, config=EngineConfig(max_seq_len=4, enable_cuda_graph=False)
    )
    with InferenceEngine(
        model,
        tokenizer,
        config=EngineConfig(max_seq_len=frontend_limit),
        core=core,
    ) as engine:
        chunks = _collect_async(engine.stream("abcdefgh", max_tokens=1))
    assert chunks[-1].prompt_tokens == 3
    assert chunks[-1].completion_tokens == 1


def test_async_cancel_before_admission_discards_the_unregistered_request(event_engine):
    admission = Future()
    event_engine._core.submit.side_effect = None
    event_engine._core.submit.return_value = admission

    async def consume():
        stream = event_engine.stream("hi")
        task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert event_engine._tracker._requests
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await stream.aclose()

    asyncio.run(consume())
    assert admission.cancelled()
    event_engine._core.cancel.assert_not_called()


def test_generate_completed_refills_window_and_yields_out_of_order(event_engine):
    submitted_batches = []
    admitted = {}

    def submit(specs):
        rids = [s.request_id for s in specs]
        submitted_batches.append(rids)
        for spec in specs:
            admitted[spec.request_id] = list(spec.prompt_ids)
        reply = Future()
        reply.set_result(rids)
        return reply

    event_engine._core.submit.side_effect = submit

    def finish(rid, text):
        events = [TokenDelta(rid, ord(ch), i + 1) for i, ch in enumerate(text)]
        events.append(RequestFinished(rid, "stop", len(admitted[rid]), len(text)))
        event_engine._tracker(events)

    stream = event_engine.generate_completed(
        ["p0", "p1", "p2", "p3"], max_in_flight=2, idle_timeout=2.0
    )

    def driver():
        while len(submitted_batches) < 1:
            threading.Event().wait(0.005)
        r0, r1 = submitted_batches[0]
        finish(r1, "B")
        while len(submitted_batches) < 2:
            threading.Event().wait(0.005)
        r2 = submitted_batches[1][0]
        finish(r2, "C")
        while len(submitted_batches) < 3:
            threading.Event().wait(0.005)
        r3 = submitted_batches[2][0]
        finish(r0, "A")
        finish(r3, "D")

    t = threading.Thread(target=driver)
    t.start()
    results = list(stream)
    t.join(timeout=5)
    assert not t.is_alive()
    assert [len(b) for b in submitted_batches] == [2, 1, 1]
    assert results[0] == (1, "B")
    assert dict(results) == {0: "A", 1: "B", 2: "C", 3: "D"}


def test_generate_completed_early_close_cancels_remaining(event_engine):
    admitted = []

    def submit(specs):
        rids = [s.request_id for s in specs]
        admitted.extend(rids)
        if len(admitted) == 2:
            r0 = admitted[0]
            event_engine._tracker(
                [TokenDelta(r0, ord("X"), 1), RequestFinished(r0, "stop", 1, 1)]
            )
        reply = Future()
        reply.set_result(rids)
        return reply

    event_engine._core.submit.side_effect = submit
    stream = event_engine.generate_completed(["a", "b", "c"], max_in_flight=2)
    assert next(stream) == (0, "X")
    stream.close()
    assert event_engine._core.cancel.call_count == 2


def test_generate_completed_idle_timeout_and_zero_max_tokens(event_engine):
    assert list(event_engine.generate_completed(["a", "b"], max_tokens=0)) == [
        (0, ""),
        (1, ""),
    ]
    event_engine._core.submit.assert_not_called()

    def _resolved(specs):
        reply = Future()
        reply.set_result([s.request_id for s in specs])
        return reply

    event_engine._core.submit.side_effect = _resolved
    with pytest.raises(TimeoutError, match="stalled"):
        list(event_engine.generate_completed(["a"], max_in_flight=1, idle_timeout=0.02))
    event_engine._core.cancel.assert_called_once()


def test_generate_completed_real_cpu_engine_matches_generate():
    torch.manual_seed(0)
    cfg = make_rollout_config(max_position_embeddings=32)
    model = AutoRegressiveLM(cfg).eval()
    tokenizer = FakeTokenizer()
    core = EngineLoop(
        model=model,
        config=EngineConfig(
            max_batch_size=2,
            max_seq_len=32,
            device="cpu",
            dtype=torch.float32,
            enable_cuda_graph=False,
        ),
    )
    engine = InferenceEngine(model, tokenizer, core=core)
    prompts = ["hi", "hello world", "a", "testing continuous", "xy"]
    greedy = SamplingParams(temperature=0.0)
    try:
        expected = engine.generate(prompts, sampling=greedy, max_tokens=4)
        got = dict(
            engine.generate_completed(
                prompts, sampling=greedy, max_tokens=4, max_in_flight=3
            )
        )
    finally:
        engine.shutdown()
    assert [got[i] for i in range(len(prompts))] == expected
