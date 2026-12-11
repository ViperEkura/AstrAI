"""Local single-node CPU tests for AsyncRoundCoordinator over real mp.Pipe workers."""

from typing import List, Set

import pytest
import torch
from torch import nn

from astrai.trainer.rollout.async_round import AsyncRoundCoordinator
from astrai.trainer.rollout.protocol import (
    GenerationRequest,
    GenerationResult,
    MessageKind,
    RolloutMessage,
    WorkerReady,
    recv_message,
    send_message,
)
from astrai.trainer.rollout.types import (
    BaseRewardModel,
    RawRollout,
    ResolvedAsyncRolloutConfig,
    SamplingParams,
    slice_seeds,
)


def _dummy_model_fn():
    return nn.Linear(4, 4)


class _FakeWeightChannel:
    def __init__(self, policy_version: int):
        self.version = policy_version
        self.layout = [("weight", (4, 4), "float32")]
        self.fanout_seconds = 0.0
        self.broadcasts = 0
        self.closed = False
        self._pending: Set[int] = set()

    def prepare_rendezvous(self, world_size: int, timeout_s: float) -> int:
        return 29500

    def connect(self, rank: int, world_size: int, port: int, timeout_s: float) -> None:
        return None

    def begin_fanout(self, indices: List[int]) -> None:
        self._pending = set(indices)

    def broadcast(self) -> None:
        self.broadcasts += 1

    def acknowledge(self, index: int) -> None:
        self._pending.remove(index)

    def mark_committed(self, version: int) -> None:
        self.version = version

    def close(self, force: bool = False) -> None:
        self.closed = True


class _SeedEchoReward(BaseRewardModel):
    def score(self, messages, ground_truths=None, **kwargs):
        return torch.tensor(
            [[float(len(m[-1]["content"])) for m in group] for group in messages],
            dtype=torch.float32,
        )


def _fake_worker(conn, spec):
    """Spawned CPU worker speaking the exact local Pipe protocol."""
    try:
        send_message(
            conn,
            RolloutMessage(
                MessageKind.MODEL_READY,
                request_id=0,
                policy_version=spec.policy_version,
            ),
        )
        init_cmd = recv_message(conn)
        assert init_cmd.kind == MessageKind.WEIGHT_SYNC
        version = init_cmd.policy_version
        send_message(
            conn,
            RolloutMessage(
                MessageKind.WEIGHT_SYNC_ACK,
                request_id=init_cmd.request_id,
                policy_version=version,
            ),
        )
        send_message(
            conn,
            RolloutMessage(
                MessageKind.READY,
                request_id=0,
                policy_version=version,
                payload=WorkerReady(cuda_graph_enabled=False, peak_gpu_memory=123),
            ),
        )
        group_size = spec.params.group_size
        while True:
            cmd = recv_message(conn)
            if cmd.kind == MessageKind.STOP:
                break
            if cmd.kind == MessageKind.WEIGHT_SYNC:
                version = cmd.policy_version
                send_message(
                    conn,
                    RolloutMessage(
                        MessageKind.WEIGHT_SYNC_ACK,
                        request_id=cmd.request_id,
                        policy_version=version,
                    ),
                )
            elif cmd.kind == MessageKind.GENERATE:
                req: GenerationRequest = cmd.payload
                prompts = req.batch["instruction"]
                if any("BOOM" in p for p in prompts):
                    send_message(
                        conn,
                        RolloutMessage(
                            MessageKind.ERROR,
                            request_id=cmd.request_id,
                            payload="simulated worker failure",
                        ),
                    )
                    return
                n = len(prompts)
                raw = RawRollout(
                    prompts=torch.ones(n, 2, dtype=torch.long),
                    prompt_mask=torch.ones(n, 2, dtype=torch.bool),
                    responses=torch.tensor(
                        [
                            [
                                [req.seeds[i * group_size + g] % 1000]
                                for g in range(group_size)
                            ]
                            for i in range(n)
                        ],
                        dtype=torch.long,
                    ),
                    response_mask=torch.ones(n, group_size, 1, dtype=torch.bool),
                    logprobs_old=torch.full((n, group_size, 1), -0.5),
                    policy_version=version,
                    prompt_texts=list(prompts),
                    response_texts=[
                        [
                            f"{prompts[i]}:v{version}:s{req.seeds[i * group_size + g]}"
                            for g in range(group_size)
                        ]
                        for i in range(n)
                    ],
                    finish_reasons=[["stop"] * group_size for _ in range(n)],
                )
                send_message(
                    conn,
                    RolloutMessage(
                        MessageKind.RESULT,
                        request_id=cmd.request_id,
                        round_id=cmd.round_id,
                        policy_version=version,
                        payload=GenerationResult(raw, 0.01, 456),
                    ),
                )
    finally:
        conn.close()


def _make_coordinator(max_policy_lag: int = 1):
    channel = _FakeWeightChannel(policy_version=0)
    cfg = ResolvedAsyncRolloutConfig(
        learner_device="cpu",
        devices=("cpu:0", "cpu:1"),
        params=SamplingParams(group_size=2, max_tokens=4, temperature=0.7),
        max_seq_len=32,
        max_prompts_per_worker=2,
        startup_timeout_s=15.0,
        generation_timeout_s=15.0,
        weight_timeout_s=15.0,
        max_policy_lag=max_policy_lag,
        random_seed=42,
        sample_cursor=0,
    )
    coord = AsyncRoundCoordinator(
        config=cfg,
        source=_dummy_model_fn(),
        model_fn=_dummy_model_fn,
        param_path="unused",
        reward_model=_SeedEchoReward(),
        policy_version=0,
        model_dtype=torch.float32,
        worker_target=_fake_worker,
        weight_channel=channel,
    )
    return coord, channel


def test_async_coordinator_handshake_sharding_lookahead_and_stale_retry():
    coord, channel = _make_coordinator(max_policy_lag=0)
    try:
        assert channel.broadcasts == 1
        assert coord.worker_cuda_graph_enabled == {"cpu:0": False, "cpu:1": False}
        assert coord.peak_gpu_memory == {"cpu:0": 123, "cpu:1": 123}

        batches = [
            {"instruction": ["p0", "p1", "p2"]},
            {"instruction": ["p3", "p4", "p5"]},
        ]
        results = []
        for idx, rollout in enumerate(coord.iter_rounds(batches, lambda: False)):
            results.append(rollout)
            if idx == 0:
                # Advance policy version so lookahead round 2 becomes stale (lag=1 > 0)
                coord.apply_weight_update(None, lambda v: v)

        assert len(results) == 2
        assert results[0].prompt_texts == ["p0", "p1", "p2"]
        assert results[0].policy_version == 0
        # Round 2 retried under policy_version=1 after stale detection
        assert results[1].prompt_texts == ["p3", "p4", "p5"]
        assert results[1].policy_version == 1
        assert channel.broadcasts == 2
        assert coord.generated_tokens == 12
    finally:
        coord.close()

    assert channel.closed is True
    assert all(not p.is_alive() for p in coord._processes)


def test_async_coordinator_propagates_worker_error_and_cleans_up():
    coord, channel = _make_coordinator()
    handle = coord.submit_round({"instruction": ["ok", "BOOM"]})
    with pytest.raises(RuntimeError, match="simulated worker failure"):
        coord.collect_round(handle)
    assert channel.closed is True
    assert all(not p.is_alive() for p in coord._processes)


def test_raw_rollout_select_merge_and_slice_seeds():
    raw = RawRollout(
        prompts=torch.tensor([[1, 2], [3, 4], [5, 6]]),
        prompt_mask=torch.ones(3, 2, dtype=torch.bool),
        responses=torch.arange(12).reshape(3, 2, 2),
        response_mask=torch.ones(3, 2, 2, dtype=torch.bool),
        logprobs_old=torch.zeros(3, 2, 2),
        policy_version=2,
        prompt_texts=["a", "b", "c"],
        response_texts=[["a0", "a1"], ["b0", "b1"], ["c0", "c1"]],
        finish_reasons=[["stop", "stop"]] * 3,
        ground_truths=["ga", "gb", "gc"],
    )
    sub_a = raw.select([2, 0])
    sub_b = raw.select([1])
    merged = RawRollout.merge([([2, 0], sub_a), ([1], sub_b)], total=3)
    assert torch.equal(merged.prompts, raw.prompts)
    assert torch.equal(merged.responses, raw.responses)
    assert merged.prompt_texts == ["a", "b", "c"]
    assert merged.ground_truths == ["ga", "gb", "gc"]
    assert slice_seeds([10, 11, 20, 21, 30, 31], [2, 0], group_size=2) == [
        30,
        31,
        10,
        11,
    ]
