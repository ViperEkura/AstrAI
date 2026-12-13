import threading
import time
from unittest.mock import patch

import pytest
import torch

from astrai.extension import op_backend, snapshot_op_selection
from astrai.inference import GenerationResult
from astrai.inference.core.loop import EngineLoop
from astrai.inference.types import OutputEventSink
from astrai.model.autoregressive_lm import AutoRegressiveLM
from tests.support.models import make_rollout_config
from tests.support.scheduler import make_real_scheduler
from tests.support.tokenizers import FakeTokenizer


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
            assert scheduler.add_request("prompt", request_id=request_id) == request_id
            if index % 2 == 0:
                assert scheduler.cancel_request(request_id)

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
        attention="torch", rotary="torch", swiglu="torch", syrk="torch", symm="torch"
    ):
        scheduler, _, _ = make_real_scheduler("cpu")
    observed = []

    def observe_backend(*args, **kwargs):
        observed.append(
            tuple(
                snapshot_op_selection().choice(op)[0]
                for op in ("attention", "rotary", "swiglu", "syrk", "symm")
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
            scheduler.add_request(f"waiting-{index}", max_tokens=32)
            for index in range(32)
        ]

        assert all(scheduler.cancel_request(request_id) for request_id in request_ids)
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
        request_id = scheduler.add_request("active", max_tokens=32)
        scheduler.scheduler.admit_requests()

        before = scheduler.get_stats()
        assert before["running"] == 1
        assert before["in_flight_tasks"] == 1
        assert before["kv_cache_tasks"] == 1

        assert scheduler.cancel_request(request_id)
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
            scheduler.scheduler.kv_manager,
            "alloc",
            side_effect=blocking_alloc,
        ):
            scheduler.start()
            request_id = scheduler.add_request("allocation-race", max_tokens=32)
            assert allocation_started.wait(timeout=5)
            assert scheduler.cancel_request(request_id)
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


def test_run_batch_queues_beyond_active_capacity(cpu_device):
    cfg = make_rollout_config(max_position_embeddings=64)
    model = AutoRegressiveLM(cfg).to(device=cpu_device, dtype=torch.bfloat16).eval()
    scheduler = EngineLoop(
        model=model,
        tokenizer=FakeTokenizer(),
        max_batch_size=2,
        max_seq_len=64,
        enable_cuda_graph=False,
    )
    prompts = [[10, 20 + index] for index in range(5)]
    seeds = [100 + index for index in range(5)]
    try:
        batch = scheduler.run_batch(
            prompts,
            max_tokens=3,
            top_k=0,
            seeds=seeds,
            return_logprobs=True,
        )
        single = [
            scheduler.run_batch(
                [prompt],
                max_tokens=3,
                top_k=0,
                seeds=[seed],
                return_logprobs=True,
            )[0]
            for prompt, seed in zip(prompts, seeds)
        ]
        assert [tokens for tokens, _ in batch] == [tokens for tokens, _ in single]
        for (_, actual), (_, expected) in zip(batch, single):
            assert actual == pytest.approx(expected)
        assert scheduler.get_stats()["kv_cache_tasks"] == 0
        assert scheduler.get_stats()["waiting"] == 0
    finally:
        scheduler.stop()


def test_run_batch_execution_failure_releases_queued_kv(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    scheduler.scheduler.max_batch_size = 2
    try:
        with patch.object(
            scheduler.model_runner,
            "execute_model",
            side_effect=RuntimeError("injected execution failure"),
        ):
            with pytest.raises(RuntimeError, match="injected execution failure"):
                scheduler.run_batch(
                    [[10, 20], [11, 21], [12, 22]],
                    max_tokens=2,
                )
        assert scheduler.get_stats()["waiting"] == 0
        assert scheduler.get_stats()["kv_cache_tasks"] == 0
        assert scheduler.scheduler.metrics._timings == {}
    finally:
        scheduler.stop()


def test_run_batch_tokens_match_full_sequence_forward(cpu_device):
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
                    input_ids,
                    input_mask=input_mask,
                    position_ids=position_ids,
                )["logits"][:, -1, :]
            token = logits.argmax(dim=-1).item()
            expected.append(token)
            sequence.append(token)

        result = scheduler.run_batch(
            prompt_ids_list=[prompt], max_tokens=2, temperature=0
        )
        assert result == [expected]
    finally:
        scheduler.stop()


def test_run_batch_return_logprobs_aligned(cpu_device):
    """return_logprobs=True gives (token_ids, logprobs) tuples with equal len."""
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        prompts = [[10, 20, 30, 40]]
        results = scheduler.run_batch(
            prompts, max_tokens=5, temperature=1.0, return_logprobs=True
        )
        assert len(results) == 1
        token_ids, logprobs = results[0]
        assert len(token_ids) == len(logprobs)
        assert all(lp <= 1e-5 for lp in logprobs)  # logprobs ≤ 0
    finally:
        scheduler.stop()


def test_ragged_prefill_matches_sequential_greedy_tokens_and_logprobs(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    prompts = [
        [10, 20, 30],
        [5, 6, 7, 8],
        [40, 41, 42, 43, 44],
    ]
    try:
        ragged = scheduler.run_batch(
            prompts, max_tokens=1, temperature=0, return_logprobs=True
        )
        sequential = [
            scheduler.run_batch(
                [prompt], max_tokens=1, temperature=0, return_logprobs=True
            )[0]
            for prompt in prompts
        ]

        assert [result[0] for result in ragged] == [result[0] for result in sequential]
        for ragged_result, sequential_result in zip(ragged, sequential):
            assert ragged_result[1] == pytest.approx(sequential_result[1], abs=1e-6)
    finally:
        scheduler.stop()


def test_run_batch_stop_id_terminates(cpu_device):
    """A token matching stop_ids terminates generation for that prompt."""
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        # Make every token a stop id: generation must end after exactly
        # one token (the stop token itself) instead of running to max_tokens.
        scheduler.scheduler.generation_config["eos_token_id"] = list(range(200))
        prompts = [[10, 20, 30]]
        results = scheduler.run_batch(prompts, max_tokens=32, temperature=1.0)
        assert len(results[0]) == 1
    finally:
        scheduler.stop()


def test_run_batch_empty_prompts(cpu_device):
    """Empty prompt list yields empty result list."""
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        assert scheduler.run_batch([], max_tokens=4) == []
    finally:
        scheduler.stop()


def test_run_batch_details_distinguish_rejection_from_success(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        long_prompt = list(range(100))
        results = scheduler.run_batch(
            [long_prompt, [10, 20]],
            max_tokens=2,
            temperature=0,
            return_logprobs=True,
            return_details=True,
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


def test_run_batch_details_report_non_positive_max_tokens(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        result = scheduler.run_batch([[10, 20]], max_tokens=0, return_details=True)[0]
        assert result.finish_reason == "rejected"
        assert result.error_reason == "max_tokens_non_positive"
    finally:
        scheduler.stop()


def test_run_batch_details_report_allocation_failure(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        with patch.object(
            scheduler.scheduler.kv_manager, "alloc", return_value=[False]
        ):
            result = scheduler.run_batch([[10, 20]], max_tokens=2, return_details=True)[
                0
            ]
        assert result.finish_reason == "rejected"
        assert result.error_reason == "kv_cache_allocation_failed"
    finally:
        scheduler.stop()


def test_run_batch_details_report_extension_failure_and_cleanup(cpu_device):
    scheduler, _tok, _model = make_real_scheduler(cpu_device)
    try:
        with patch.object(
            scheduler,
            "execute_synchronously",
            side_effect=lambda requests, **_kwargs: ([], list(requests)),
        ):
            result = scheduler.run_batch([[10, 20]], max_tokens=2, return_details=True)[
                0
            ]

        assert result.finish_reason == "rejected"
        assert result.error_reason == "kv_cache_extension_failed"
        assert scheduler.scheduler.kv_manager._states == {}
        assert scheduler.scheduler.metrics._timings == {}
    finally:
        scheduler.stop()


def test_admission_rejects_requests_that_can_never_fit(cpu_device):
    """The livelock guard: a prompt larger than the whole paged pool is
    terminated (FINISH_REJECTED) instead of retrying alloc forever."""
    cfg = make_rollout_config(max_position_embeddings=64)
    model = AutoRegressiveLM(cfg).to(device=cpu_device, dtype=torch.bfloat16).eval()
    scheduler = EngineLoop(
        model=model,
        tokenizer=FakeTokenizer(),
        max_batch_size=2,
        max_seq_len=64,
        enable_cuda_graph=False,
        page_size=2,
        kv_tokens=16,  # 8 pages × 2 tokens = 16 token slots total
    )
    sink_events = []

    class _Capture(OutputEventSink):
        def __call__(self, events):
            sink_events.extend(events)

    scheduler.set_event_sink(_Capture())
    try:
        scheduler.start()
        # 60-token prompt can never fit a 16-slot pool.
        rid = scheduler.add_request(prompt="x" * 60, max_tokens=4)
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
        # And the queue drained: no spinning leftovers.
        deadline = time.time() + 5
        while time.time() < deadline and scheduler.scheduler.waiting:
            time.sleep(0.05)
        assert not scheduler.scheduler.waiting
    finally:
        scheduler.stop()


def test_enqueue_during_a_tick_preserves_batch_validation_and_cancellation():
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
        good = core.enqueue_requests(
            prompts_ids=[[1]], request_ids=["good"], max_tokens=1
        )
        duplicate = core.enqueue_requests(
            prompts_ids=[[2], [3]], request_ids=["other", "good"]
        )
        cancelled = core.enqueue_requests(prompts_ids=[[4]], request_ids=["unused"])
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
        reply = core.enqueue_requests(prompts_ids=[[1]], request_ids=["pending"])
        if not crash:
            assert not core.stop(timeout=0)
        resume.set()
        with pytest.raises(RuntimeError, match="failed tick" if crash else "stopped"):
            reply.result(timeout=5)
        with pytest.raises(RuntimeError, match="stopping or stopped"):
            core.enqueue_requests(prompts_ids=[[2]], request_ids=["late"])
    finally:
        resume.set()
        core.stop()


def test_cancel_request_drains_on_next_tick_without_lock_starvation():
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
        admit = core.enqueue_requests(
            prompts_ids=[[1, 2]], request_ids=["req-1"], max_tokens=64
        )
        assert admit.result(timeout=5) == ["req-1"]
        assert in_tick.wait(5)

        # Non-blocking cancellation queues without waiting on the tick lock
        assert core.cancel_request("req-1") is True
        assert core.cancel_request("req-1") is False
        assert core.cancel_request("nonexistent") is False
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


def test_rep_window_zero_does_not_penalize_prompt_tokens():
    """rep_window=0 must not slice prompt_ids[-0:] (the entire prompt)."""
    from astrai.inference.core.request import Request
    from astrai.inference.interface import SchedulerOutput
    from astrai.inference.types import SamplingParams

    core, _, _ = make_real_scheduler("cpu")
    runner = core.model_runner
    vocab = runner.model.config.vocab_size
    logits = torch.zeros(1, vocab)
    logits[0, 5] = 4.0
    logits[0, 6] = 3.0

    # Prompt contains token 5 many times; with rep_window=0 it must not be penalized.
    req = Request(
        "r0",
        prompt_ids=[5, 5, 5, 5, 5],
        max_tokens=1,
        sampling=SamplingParams(temperature=0.0, frequency_penalty=2.0, rep_window=0),
    )
    exec_req = req.execution("prefill", 0, 5)
    plan = SchedulerOutput(step_id=1, policy_version=0, requests=(exec_req,))
    pending = runner._submit_sample(
        logits.clone(), [exec_req], return_logprobs=False, plan=plan
    )
    assert pending.tokens[0].item() == 5

    # With rep_window=5, prompt occurrences ARE penalized and argmax flips to 6.
    req_window = Request(
        "r1",
        prompt_ids=[5, 5, 5, 5, 5],
        max_tokens=1,
        sampling=SamplingParams(temperature=0.0, frequency_penalty=2.0, rep_window=5),
    )
    exec_window = req_window.execution("prefill", 0, 5)
    plan_window = SchedulerOutput(step_id=2, policy_version=0, requests=(exec_window,))
    pending_penalized = runner._submit_sample(
        logits.clone(), [exec_window], return_logprobs=False, plan=plan_window
    )
    assert pending_penalized.tokens[0].item() == 6


def test_execute_requests_skips_drain_after_fence_failure():
    from unittest.mock import MagicMock

    from astrai.inference.core.request import Request

    core, _, _ = make_real_scheduler("cpu")
    orig_drain = core.drain

    def guarded_drain(count=None):
        assert not core._shutdown_failed, "drain called after failed fence"
        return orig_drain(count)

    core.drain = MagicMock(side_effect=guarded_drain)
    core.model_runner.execute_model = MagicMock(side_effect=RuntimeError("submit boom"))
    core.model_runner.synchronize = MagicMock(
        side_effect=RuntimeError("cuda illegal memory access")
    )

    req = Request("fail-fence", prompt_ids=[1, 2], max_tokens=1)
    with pytest.raises(RuntimeError, match="cuda illegal memory access"):
        core.execute_requests([req])
    assert core._shutdown_failed is True


def test_non_zero_cuda_device_binding_in_result_ring_and_busy_loop(monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from astrai.inference.worker.pending import PendingExecution, ResultRing

    device_stack = []
    stream_devices = []
    event_records = []
    set_devices = []

    class FakeStream:
        def __init__(self, device=None):
            self.device = device
            stream_devices.append(device)

        def wait_event(self, event):
            pass

    class FakeEvent:
        def __init__(self):
            self.created_on = device_stack[-1] if device_stack else None

        def record(self, stream=None):
            event_records.append(
                (self.created_on, device_stack[-1] if device_stack else None, stream)
            )

        def synchronize(self):
            pass

    @contextmanager
    def fake_device_ctx(dev):
        device_stack.append(torch.device(dev))
        try:
            yield
        finally:
            device_stack.pop()

    @contextmanager
    def fake_stream_ctx(stream):
        yield

    compute_stream = FakeStream(device=torch.device("cuda:1"))
    stream_devices.clear()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "device", fake_device_ctx)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: (
            compute_stream
            if torch.device(dev) == torch.device("cuda:1")
            else (_ for _ in ()).throw(AssertionError(f"wrong device {dev}"))
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda dev: set_devices.append(torch.device(dev))
    )
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, pin_memory=False, **kwargs: orig_empty(*args, **kwargs),
    )

    ring = ResultRing(max_batch_size=2, device="cuda:1")
    assert stream_devices == [torch.device("cuda:1")]
    assert all(
        slot["event"].created_on == torch.device("cuda:1") for slot in ring._slots
    )

    pending = PendingExecution(snapshot=MagicMock(), tokens=torch.tensor([3, 4]))
    ring.post(pending)
    assert len(event_records) == 2
    assert event_records[0] == (
        torch.device("cuda:1"),
        torch.device("cuda:1"),
        compute_stream,
    )
    assert event_records[1][1] == torch.device("cuda:1")
    assert event_records[1][2] is ring._copy_stream

    # Verify EngineLoop._run_busy_loop calls torch.cuda.set_device for cuda:1.
    core, _, _ = make_real_scheduler("cpu")
    core.device = "cuda:1"
    core.stop_event.set()
    core._run_busy_loop()
    assert set_devices == [torch.device("cuda:1")]
