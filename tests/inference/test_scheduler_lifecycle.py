import threading
import time
from unittest.mock import patch

import pytest
import torch

from astrai.extension import op_backend, snapshot_op_selection
from astrai.inference import GenerationResult
from astrai.inference.core.loop import EngineLoop
from astrai.inference.core.request import Request
from astrai.inference.types import (
    EngineConfig,
    OutputEventSink,
    RequestSpec,
    SamplingParams,
)
from astrai.model.autoregressive_lm import AutoRegressiveLM
from tests.support.models import make_rollout_config
from tests.support.tokenizers import FakeTokenizer


def make_real_scheduler(device, *, max_batch_size=8, **config_kwargs):
    """Build an EngineLoop backed by a tiny real model for lifecycle/run tests."""
    cfg = make_rollout_config(max_position_embeddings=64)
    model = AutoRegressiveLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    tokenizer = FakeTokenizer()
    model.generation_config = {"eos_token_id": tokenizer.eos_token_id}
    loop = EngineLoop(
        model=model,
        config=EngineConfig(
            max_batch_size=max_batch_size,
            max_seq_len=64,
            **config_kwargs,
        ),
    )
    return loop, tokenizer, model


def _enqueue_direct(loop: EngineLoop, spec: RequestSpec) -> str:
    with loop.lock:
        req = Request.from_spec(
            spec,
            max_seq_len=loop.max_seq_len,
            default_eos_ids=loop.scheduler.stop_ids,
            truncate_prompt=True,
            emit_events=True,
        )
        return loop.scheduler.enqueue([req], emit_events=True)[0]


def _run_threads(*workers, timeout=10.0):
    errors = []

    def run(worker):
        try:
            worker()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(worker,)) for worker in workers]
    try:
        for thread in threads:
            thread.start()
    finally:
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=timeout)
    assert all(not thread.is_alive() for thread in threads)
    if errors:
        raise errors[0]


def test_concurrent_submission_cancellation_and_stats():
    scheduler, _, _ = make_real_scheduler("cpu")
    ready = threading.Barrier(6)

    def mutate(worker):
        ready.wait(timeout=5)
        for index in range(10):
            request_id = f"{worker}-{index}"
            got = _enqueue_direct(
                scheduler, RequestSpec((1, 2, 3), request_id=request_id)
            )
            assert got == request_id
            if index % 2 == 0:
                assert scheduler.cancel(request_id)

    def observe():
        ready.wait(timeout=5)
        for _ in range(50):
            assert scheduler.get_stats()["total_tasks"] >= 0

    try:
        _run_threads(observe, *(lambda worker=i: mutate(worker) for i in range(5)))
        assert {request.request_id for request in scheduler.scheduler.waiting} == {
            f"{worker}-{index}" for worker in range(5) for index in (1, 3, 5, 7, 9)
        }
        assert scheduler.get_stats()["cancelled_total"] == 25
    finally:
        scheduler.stop()


def test_generation_loop_activates_full_selection_in_worker_thread():
    with op_backend(
        attention="torch",
        rotary="torch",
        swiglu="torch",
        syrk="torch",
        newton_schulz="torch",
    ):
        scheduler, _, _ = make_real_scheduler("cpu")
    observed = []

    def observe_backend(*args, **kwargs):
        observed.append(
            tuple(
                snapshot_op_selection().choice(op)[0]
                for op in ("attention", "rotary", "swiglu", "syrk", "newton_schulz")
            )
        )
        scheduler.stop_event.set()

    scheduler.scheduler.wait_for_requests = observe_backend
    scheduler.start()
    scheduler.loop_thread.join(timeout=5)
    assert not scheduler.loop_thread.is_alive()
    assert scheduler.op_selection.choice("rotary")[0] == "torch"
    assert observed == [("torch",) * 5]
    scheduler.stop()


def test_cancel_waiting_task_storm_returns_to_baseline(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        request_ids = [
            _enqueue_direct(scheduler, RequestSpec((10 + index, 20), max_tokens=32))
            for index in range(32)
        ]

        assert all(scheduler.cancel(request_id) for request_id in request_ids)
        stats = scheduler.get_stats()
        assert stats["running"] == 0
        assert stats["waiting_tasks"] == 0
        assert stats["in_flight_tasks"] == 0
        assert stats["kv_cache_tasks"] == 0
        assert stats["cancelled_total"] == len(request_ids)
    finally:
        scheduler.stop()


def test_cancel_active_task_releases_metrics_and_kv(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        request_id = _enqueue_direct(scheduler, RequestSpec((1, 2, 3), max_tokens=32))
        scheduler.scheduler.admit_requests()

        before = scheduler.get_stats()
        assert before["running"] == 1
        assert before["in_flight_tasks"] == 1
        assert before["kv_cache_tasks"] == 1

        assert scheduler.cancel(request_id)
        scheduler.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            after = scheduler.get_stats()
            if (
                after["running"] == 0
                and after["in_flight_tasks"] == 0
                and after["kv_cache_tasks"] == 0
            ):
                break
            time.sleep(0.01)

        assert after["running"] == 0
        assert after["waiting_tasks"] == 0
        assert after["in_flight_tasks"] == 0
        assert after["kv_cache_tasks"] == 0
        assert after["cancelled_total"] == 1
    finally:
        scheduler.stop()


def test_cancel_during_kv_allocation_releases_metrics_and_kv(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    allocation_started = threading.Event()
    continue_allocation = threading.Event()
    original_alloc = scheduler.scheduler.kv_manager.alloc

    def blocking_alloc(*args, **kwargs):
        allocation_started.set()
        assert continue_allocation.wait(timeout=5)
        return original_alloc(*args, **kwargs)

    try:
        with patch.object(
            scheduler.scheduler.kv_manager, "alloc", side_effect=blocking_alloc
        ):
            scheduler.start()
            request_id = scheduler.submit(
                [RequestSpec((1, 2, 3), max_tokens=32)]
            ).result(timeout=5)[0]
            assert allocation_started.wait(timeout=5)
            assert scheduler.cancel(request_id)
            continue_allocation.set()

            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                stats = scheduler.get_stats()
                if (
                    stats["running"] == 0
                    and stats["waiting_tasks"] == 0
                    and stats["in_flight_tasks"] == 0
                    and stats["kv_cache_tasks"] == 0
                ):
                    break
                time.sleep(0.01)

        assert stats["running"] == 0
        assert stats["waiting_tasks"] == 0
        assert stats["in_flight_tasks"] == 0
        assert stats["kv_cache_tasks"] == 0
        assert stats["cancelled_total"] == 1
    finally:
        continue_allocation.set()
        scheduler.stop()


def test_run_queues_beyond_active_capacity(cpu_device):
    scheduler, _, _ = make_real_scheduler(
        cpu_device, max_batch_size=2, enable_cuda_graph=False
    )
    prompts = [[10, 20 + index] for index in range(5)]
    seeds = [100 + index for index in range(5)]
    specs = [
        RequestSpec(
            prompt,
            max_tokens=3,
            sampling=SamplingParams(top_k=0, seed=seed),
        )
        for prompt, seed in zip(prompts, seeds)
    ]
    try:
        batch = scheduler.run(specs, return_logprobs=True)
        single = [scheduler.run([spec], return_logprobs=True)[0] for spec in specs]
        assert [r.token_ids for r in batch] == [r.token_ids for r in single]
        for actual, expected in zip(batch, single):
            assert actual.logprobs == pytest.approx(expected.logprobs)
        assert scheduler.get_stats()["kv_cache_tasks"] == 0
        assert scheduler.get_stats()["waiting"] == 0
    finally:
        scheduler.stop()


def test_run_execution_failure_releases_queued_kv(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    scheduler.scheduler.max_batch_size = 2
    try:
        with patch.object(
            scheduler.model_runner,
            "execute_model",
            side_effect=RuntimeError("injected execution failure"),
        ):
            with pytest.raises(RuntimeError, match="injected execution failure"):
                scheduler.run(
                    [
                        RequestSpec(p, max_tokens=2)
                        for p in ([10, 20], [11, 21], [12, 22])
                    ]
                )
        assert scheduler.get_stats()["waiting"] == 0
        assert scheduler.get_stats()["kv_cache_tasks"] == 0
        assert scheduler.scheduler.metrics._timings == {}
    finally:
        scheduler.stop()


def test_run_tokens_match_full_sequence_forward(cpu_device):
    scheduler, _tok, model = make_real_scheduler(cpu_device)
    prompt = [10, 20, 30, 40]
    try:
        expected = []
        sequence = list(prompt)
        for _ in range(2):
            input_ids = torch.tensor([sequence], dtype=torch.long, device=cpu_device)
            position_ids = torch.arange(len(sequence), device=cpu_device).unsqueeze(0)
            input_mask = torch.ones(
                1, len(sequence), len(sequence), dtype=torch.bool, device=cpu_device
            ).tril()
            with torch.inference_mode():
                logits = model(
                    input_ids, input_mask=input_mask, position_ids=position_ids
                )["logits"][:, -1, :]
            token = logits.argmax(dim=-1).item()
            expected.append(token)
            sequence.append(token)

        result = scheduler.run(
            [
                RequestSpec(
                    prompt, max_tokens=2, sampling=SamplingParams(temperature=0.0)
                )
            ]
        )
        assert [r.token_ids for r in result] == [expected]
    finally:
        scheduler.stop()


def test_run_return_logprobs_aligned(cpu_device):
    """return_logprobs=True populates logprobs aligned with token_ids."""
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        results = scheduler.run(
            [
                RequestSpec(
                    [10, 20, 30, 40],
                    max_tokens=5,
                    sampling=SamplingParams(temperature=1.0),
                )
            ],
            return_logprobs=True,
        )
        assert len(results) == 1
        assert len(results[0].token_ids) == len(results[0].logprobs)
        assert all(lp <= 1e-5 for lp in results[0].logprobs)
    finally:
        scheduler.stop()


def test_ragged_prefill_matches_sequential_greedy_tokens_and_logprobs(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    specs = [
        RequestSpec(p, max_tokens=1, sampling=SamplingParams(temperature=0.0))
        for p in ([10, 20, 30], [5, 6, 7, 8], [40, 41, 42, 43, 44])
    ]
    try:
        ragged = scheduler.run(specs, return_logprobs=True)
        sequential = [scheduler.run([spec], return_logprobs=True)[0] for spec in specs]

        assert [r.token_ids for r in ragged] == [r.token_ids for r in sequential]
        for ragged_result, sequential_result in zip(ragged, sequential):
            assert ragged_result.logprobs == pytest.approx(
                sequential_result.logprobs, abs=1e-6
            )
    finally:
        scheduler.stop()


def test_run_stop_id_terminates(cpu_device):
    """A token matching eos_token_ids terminates generation for that prompt."""
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        results = scheduler.run(
            [
                RequestSpec(
                    [10, 20, 30],
                    max_tokens=32,
                    sampling=SamplingParams(temperature=1.0),
                    eos_token_ids=frozenset(range(200)),
                )
            ]
        )
        assert len(results[0].token_ids) == 1
        assert results[0].finish_reason == "stop"
    finally:
        scheduler.stop()


def test_run_empty_prompts(cpu_device):
    """Empty spec list yields empty result list."""
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        assert scheduler.run([]) == []
    finally:
        scheduler.stop()


def test_run_details_distinguish_rejection_from_success(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        long_prompt = list(range(100))
        results = scheduler.run(
            [
                RequestSpec(
                    long_prompt, max_tokens=2, sampling=SamplingParams(temperature=0.0)
                ),
                RequestSpec(
                    [10, 20], max_tokens=2, sampling=SamplingParams(temperature=0.0)
                ),
            ],
            return_logprobs=True,
        )

        assert results[0] == GenerationResult(
            token_ids=[],
            logprobs=[],
            finish_reason="rejected",
            error_reason="prompt_too_long",
        )
        assert results[1].finish_reason in ("stop", "length")
        assert results[1].error_reason is None
        assert len(results[1].token_ids) == len(results[1].logprobs)
    finally:
        scheduler.stop()


def test_run_details_report_non_positive_max_tokens(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        result = scheduler.run([RequestSpec([10, 20], max_tokens=0)])[0]
        assert result.finish_reason == "rejected"
        assert result.error_reason == "max_tokens_non_positive"
    finally:
        scheduler.stop()


def test_run_details_report_allocation_failure(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        with patch.object(
            scheduler.scheduler.kv_manager, "alloc", return_value=[False]
        ):
            result = scheduler.run([RequestSpec([10, 20], max_tokens=2)])[0]
        assert result.finish_reason == "rejected"
        assert result.error_reason == "kv_cache_allocation_failed"
    finally:
        scheduler.stop()


def test_run_details_report_extension_failure_and_cleanup(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        with patch.object(
            scheduler,
            "_step_sync",
            side_effect=lambda requests, **_kwargs: ([], list(requests)),
        ):
            result = scheduler.run([RequestSpec([10, 20], max_tokens=2)])[0]

        assert result.finish_reason == "rejected"
        assert result.error_reason == "kv_cache_extension_failed"
        assert scheduler.scheduler.kv_manager._states == {}
        assert scheduler.scheduler.metrics._timings == {}
    finally:
        scheduler.stop()


def test_admission_rejects_requests_that_can_never_fit(cpu_device):
    """Oversized prompts are rejected instead of retrying allocation forever."""
    scheduler, _, _ = make_real_scheduler(
        cpu_device, max_batch_size=2, enable_cuda_graph=False, page_size=2, kv_tokens=16
    )
    sink_events = []

    class _Capture(OutputEventSink):
        def __call__(self, events):
            sink_events.extend(events)

    scheduler.set_event_sink(_Capture())
    try:
        scheduler.start()
        rid = scheduler.submit([RequestSpec(tuple(range(1, 61)), max_tokens=4)]).result(
            timeout=5
        )[0]
        deadline = time.time() + 10
        while time.time() < deadline:
            if any(
                getattr(e, "request_id", None) == rid
                and getattr(e, "finish_reason", None) == "rejected"
                for e in sink_events
            ):
                break
            time.sleep(0.05)
        else:
            pytest.fail("oversized request was never rejected")
        deadline = time.time() + 5
        while time.time() < deadline and scheduler.scheduler.waiting:
            time.sleep(0.05)
        assert not scheduler.scheduler.waiting
    finally:
        scheduler.stop()


def test_submit_during_a_tick_preserves_batch_validation_and_cancellation():
    core, _, _ = make_real_scheduler("cpu")
    entered, resume = threading.Event(), threading.Event()
    tick = core.tick

    def paused_tick():
        entered.set()
        assert resume.wait(5)
        return tick()

    core.tick = paused_tick
    core.start()
    try:
        assert entered.wait(5)
        good = core.submit([RequestSpec((1,), request_id="good", max_tokens=1)])
        duplicate = core.submit(
            [
                RequestSpec((2,), request_id="other"),
                RequestSpec((3,), request_id="good"),
            ]
        )
        cancelled = core.submit([RequestSpec((4,), request_id="unused")])
        assert cancelled.cancel()
        assert not good.done()
        resume.set()
        assert good.result(timeout=5) == ["good"]
        with pytest.raises(ValueError, match="duplicate"):
            duplicate.result(timeout=5)
        assert core.get_stats()["total_tasks"] == 1
    finally:
        resume.set()
        core.stop()


@pytest.mark.parametrize("crash", [False, True])
def test_queued_admission_settles_when_the_loop_exits(crash):
    core, _, _ = make_real_scheduler("cpu")
    entered, resume = threading.Event(), threading.Event()

    def paused_tick():
        entered.set()
        assert resume.wait(5)
        if crash:
            raise RuntimeError("failed tick")
        return False

    core.tick = paused_tick
    core.start()
    try:
        assert entered.wait(5)
        reply = core.submit([RequestSpec((1,), request_id="pending")])
        if not crash:
            assert not core.stop(timeout=0)
        resume.set()
        with pytest.raises(RuntimeError, match="failed tick" if crash else "stopped"):
            reply.result(timeout=5)
        with pytest.raises(RuntimeError, match="stopping or stopped"):
            core.submit([RequestSpec((2,), request_id="late")])
    finally:
        resume.set()
        core.stop()


def test_cancel_drains_on_next_tick_without_lock_starvation():
    core, _, _ = make_real_scheduler("cpu")
    in_tick = threading.Event()
    resume = threading.Event()
    ticks_after_admit = 0
    original_tick = core.tick

    def gated_tick():
        nonlocal ticks_after_admit
        if core.scheduler.has_requests():
            ticks_after_admit += 1
            in_tick.set()
            assert resume.wait(5)
        return original_tick()

    core.tick = gated_tick
    core.start()
    try:
        admit = core.submit([RequestSpec((1, 2), request_id="req-1", max_tokens=64)])
        assert admit.result(timeout=5) == ["req-1"]
        assert in_tick.wait(5)

        assert core.cancel("req-1") is True
        assert core.cancel("req-1") is False
        assert core.cancel("nonexistent") is False
        resume.set()

        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            stats = core.get_stats()
            if stats["running"] == 0 and stats["cancelled_total"] == 1:
                break
            time.sleep(0.005)
        assert ticks_after_admit == 1
        assert core.get_stats()["running"] == 0
        assert core.get_stats()["cancelled_total"] == 1
    finally:
        resume.set()
        core.stop()


def test_rep_window_zero_does_not_penalize_prompt_tokens(cpu_device):
    loop, _, _ = make_real_scheduler(cpu_device)
    prompt = [10, 20, 30, 40]
    try:
        base = loop.run(
            [
                RequestSpec(
                    prompt,
                    max_tokens=1,
                    sampling=SamplingParams(temperature=0.0, frequency_penalty=0.0),
                )
            ]
        )[0].token_ids
        zero_window = loop.run(
            [
                RequestSpec(
                    prompt,
                    max_tokens=1,
                    sampling=SamplingParams(
                        temperature=0.0, frequency_penalty=100.0, rep_window=0
                    ),
                )
            ]
        )[0].token_ids
        assert zero_window == base
    finally:
        loop.stop()


def test_execute_requests_skips_drain_after_failed_fence(cpu_device):
    loop, _, _ = make_real_scheduler(cpu_device)
    try:
        with (
            patch.object(
                loop.model_runner,
                "execute_model",
                side_effect=RuntimeError("original cuda fault"),
            ),
            patch.object(
                loop.model_runner,
                "synchronize",
                side_effect=RuntimeError("fence failed"),
            ),
            patch.object(
                loop,
                "drain",
                side_effect=AssertionError("drain must not run after failed fence"),
            ) as drain_mock,
        ):
            # Allow exclusive() initial drain only before _execute_requests runs.
            calls = 0

            def gated_drain(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls > 1:
                    raise AssertionError("drain must not run after failed fence")

            drain_mock.side_effect = gated_drain
            with pytest.raises(RuntimeError, match="fence failed"):
                loop.run([RequestSpec([10, 20], max_tokens=2)])
    finally:
        loop._shutdown_failed = False
        loop.stop()


def test_truncated_prompt_reserves_headroom_for_positive_max_tokens():
    from astrai.inference.core.request import validate_prompt_ids

    ids, limit, err = validate_prompt_ids(
        list(range(1, 33)), max_seq_len=16, truncate=True, max_tokens=4
    )
    assert err is None
    assert len(ids) == 12
    assert ids == list(range(21, 33))
    assert limit == 4


def test_exact_window_prompt_reserves_headroom_when_truncating():
    from astrai.inference.core.request import validate_prompt_ids

    ids, limit, err = validate_prompt_ids(
        list(range(16)), max_seq_len=16, truncate=True
    )
    assert err is None and limit is None
    assert ids == list(range(1, 16))
    ids, limit, err = validate_prompt_ids(
        list(range(16)), max_seq_len=16, truncate=True, max_tokens=4
    )
    assert err is None and limit == 4
    assert ids == list(range(4, 16))


@pytest.mark.cuda
def test_engine_loop_runs_cleanly_on_non_zero_cuda_device():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    device = torch.device("cuda:1")
    torch.cuda.set_device(0)
    cfg = make_rollout_config(max_position_embeddings=64)
    model = AutoRegressiveLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    loop = EngineLoop(
        model=model,
        config=EngineConfig(
            max_batch_size=2,
            max_seq_len=64,
            device=device,
            dtype=torch.bfloat16,
            enable_cuda_graph=False,
        ),
    )
    try:
        assert loop.model_runner._result_ring._copy_stream.device == device
        loop.start()
        rids = loop.submit(
            [
                RequestSpec(
                    (1, 2, 3), max_tokens=3, sampling=SamplingParams(temperature=0.0)
                )
            ]
        ).result(timeout=10)
        assert len(rids) == 1
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and loop.get_stats()["in_flight_tasks"] > 0:
            time.sleep(0.01)
        assert loop.get_stats()["in_flight_tasks"] == 0
    finally:
        loop.stop()
