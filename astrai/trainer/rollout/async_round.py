"""One learner coordinating versioned single-node multi-GPU rollout rounds."""

import hashlib
import logging
import multiprocessing as mp
import pickle
import time
from dataclasses import dataclass
from multiprocessing.connection import wait
from typing import Callable, Dict, Iterator, List, Optional

import torch
from torch import nn

from astrai.trainer.rollout.nccl_transport import NCCLWeightChannel
from astrai.trainer.rollout.protocol import (
    GenerationRequest,
    MessageKind,
    RolloutMessage,
    RolloutProtocolError,
    recv_message,
    send_message,
)
from astrai.trainer.rollout.reward import score_rollout_rewards
from astrai.trainer.rollout.types import (
    RawRollout,
    ResolvedAsyncRolloutConfig,
    RolloutResult,
    RolloutVersionError,
    slice_batch,
    slice_seeds,
)
from astrai.trainer.rollout.worker import RolloutWorkerSpec, run_rollout_worker

logger = logging.getLogger(__name__)


def _response_seeds(
    base_seed: int,
    sample_cursor: int,
    prompts: int,
    group_size: int,
    rank: Optional[int] = None,
) -> List[int]:
    prefix = f"{base_seed}:" if rank is None else f"{base_seed}:{rank}:"
    return [
        int.from_bytes(
            hashlib.blake2b(
                f"{prefix}{sample_cursor + i}:{g}".encode(), digest_size=8
            ).digest(),
            "little",
        )
        & ((1 << 63) - 1)
        for i in range(prompts)
        for g in range(group_size)
    ]


@dataclass
class PendingRound:
    total: int
    jobs: Dict[int, List[int]]
    version: int
    round_id: int
    started: float
    request_ids: Dict[int, int]
    seeds: List[int]


class AsyncRoundCoordinator:
    """Bounded one-round lookahead with killable single-node rollout processes."""

    def __init__(
        self,
        config: ResolvedAsyncRolloutConfig,
        source: nn.Module,
        model_fn,
        param_path: str,
        reward_model,
        policy_version: int,
        model_dtype: torch.dtype,
        worker_target=None,
        weight_channel=None,
    ):
        try:
            pickle.dumps(model_fn)
        except (pickle.PickleError, AttributeError, TypeError) as exc:
            raise ValueError("async_round model_fn must be pickleable") from exc
        self.reward_model = reward_model
        self._policy_version = policy_version
        self.config = config
        self._sample_cursor = config.sample_cursor
        self._round_id = 0
        self._request_id = 0
        self._closed = False
        self.generated_tokens = 0
        self.generation_seconds = 0.0
        self.learner_wait_seconds = 0.0
        self.peak_gpu_memory: Dict[str, int] = {}
        self.worker_cuda_graph_enabled: Dict[str, bool] = {}
        self.weights = weight_channel or NCCLWeightChannel(
            source, policy_version, wire_dtype=model_dtype
        )
        self._ctx = mp.get_context("spawn")
        self._processes: List = []
        self._pipes: List = []
        self._worker_versions: List[Optional[int]] = []
        self._active_round: Optional[PendingRound] = None
        self._worker_target = worker_target or run_rollout_worker

        logger.info(
            "async rollout: learner=%s workers=%s seed=%s cursor=%s",
            next(source.parameters()).device,
            config.devices,
            config.random_seed,
            config.sample_cursor,
        )
        try:
            n_workers = len(config.devices)
            startup_deadline = time.monotonic() + config.startup_timeout_s
            self._rendezvous_port = self.weights.prepare_rendezvous(
                n_workers + 1, config.startup_timeout_s
            )
            for index, device in enumerate(config.devices):
                parent, child = self._ctx.Pipe(duplex=True)
                spec = RolloutWorkerSpec(
                    device=device,
                    model_fn=model_fn,
                    param_path=param_path,
                    params=config.params,
                    max_batch_size=config.max_batch_size,
                    max_seq_len=config.max_seq_len,
                    policy_version=policy_version,
                    model_dtype=str(model_dtype).split(".")[-1],
                    rank=index + 1,
                    world_size=n_workers + 1,
                    rendezvous_port=self._rendezvous_port,
                    nccl_timeout_s=config.weight_timeout_s,
                    layout=self.weights.layout,
                    max_prompts_per_worker=config.max_prompts_per_worker,
                )
                process = self._ctx.Process(
                    target=self._worker_target, args=(child, spec)
                )
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise
                child.close()
                self._pipes.append(parent)
                self._processes.append(process)
                self._worker_versions.append(None)

            all_indices = list(range(n_workers))
            zero_reqs = {i: 0 for i in all_indices}
            self._collect_replies(
                all_indices,
                MessageKind.MODEL_READY,
                startup_deadline,
                request_ids=zero_reqs,
                version=policy_version,
            )
            self._sync_weights(policy_version)
            ready = self._collect_replies(
                all_indices,
                MessageKind.READY,
                startup_deadline,
                request_ids=zero_reqs,
                version=policy_version,
            )
            for index, message in ready.items():
                self._worker_versions[index] = message.policy_version
                self.worker_cuda_graph_enabled[config.devices[index]] = (
                    message.payload.cuda_graph_enabled
                )
                self.peak_gpu_memory[config.devices[index]] = (
                    message.payload.peak_gpu_memory
                )
        except BaseException:
            self.close(force=True)
            raise

    @property
    def policy_version(self) -> int:
        return self._policy_version

    def _collect_replies(
        self, indices, kind, deadline, request_ids, round_id=None, version=None
    ):
        pending = set(indices)
        messages = {}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"async rollout {kind} timed out on workers {sorted(pending)}"
                )
            handles = [self._pipes[i] for i in pending] + [
                self._processes[i].sentinel for i in pending
            ]
            ready = wait(handles, timeout=remaining)
            if not ready:
                continue
            for index in list(pending):
                if self._pipes[index] in ready:
                    try:
                        message = recv_message(self._pipes[index])
                    except (EOFError, OSError) as exc:
                        raise RuntimeError(
                            f"async rollout worker {index} exited"
                        ) from exc
                    if message.kind == MessageKind.ERROR:
                        raise RuntimeError(
                            f"async rollout worker {index} failed:\n{message.payload}"
                        )
                    try:
                        message.expect(
                            kind,
                            request_ids[index],
                            round_id=round_id,
                            policy_version=version,
                        )
                    except RolloutProtocolError as exc:
                        raise RolloutProtocolError(
                            f"async rollout worker {index}: {exc}"
                        ) from exc
                    messages[index] = message
                    pending.remove(index)
            for index in pending:
                if self._processes[index].sentinel in ready:
                    raise RuntimeError(f"async rollout worker {index} exited")
        return messages

    def _send_command(self, index, kind, *, round_id=None, version=None, payload=None):
        if not self._processes[index].is_alive():
            raise RuntimeError(f"async rollout worker {index} exited")
        self._request_id += 1
        send_message(
            self._pipes[index],
            RolloutMessage(kind, self._request_id, round_id, version, payload),
        )
        return self._request_id

    def _sync_weights(self, version: int) -> None:
        missing = [
            i
            for i in range(len(self._processes))
            if self._worker_versions[i] != version
        ]
        if not missing:
            return
        if len(missing) != len(self._processes):
            raise RuntimeError("NCCL weight broadcast requires all workers")
        if self.weights.version != version:
            raise RuntimeError("learner weights have not committed requested version")
        self.weights.begin_fanout(missing)
        started = time.perf_counter()
        request_ids = {
            i: self._send_command(i, MessageKind.WEIGHT_SYNC, version=version)
            for i in missing
        }
        self.weights.connect(
            rank=0,
            world_size=len(self._processes) + 1,
            port=self._rendezvous_port,
            timeout_s=self.config.weight_timeout_s,
        )
        self.weights.broadcast()
        acks = self._collect_replies(
            missing,
            MessageKind.WEIGHT_SYNC_ACK,
            time.monotonic() + self.config.weight_timeout_s,
            request_ids,
            version=version,
        )
        for index in acks:
            self.weights.acknowledge(index)
            self._worker_versions[index] = version
        self.weights.fanout_seconds += time.perf_counter() - started

    def apply_weight_update(self, policy_version, update):
        target = self._policy_version + 1 if policy_version is None else policy_version
        if target <= self._policy_version:
            raise ValueError("policy_version must advance")
        result = update(target)
        self._policy_version = target
        self.weights.mark_committed(target)
        return result

    def iter_rounds(
        self, batches, stop_requested: Callable[[], bool]
    ) -> Iterator[RolloutResult]:
        """Generate one round ahead while the learner consumes the current one."""
        batches = iter(batches)
        batch = next(batches, None)
        if batch is None:
            return
        handle = self.submit_round(batch)
        while batch is not None and not stop_requested():
            try:
                rollout = self.collect_round(handle)
            except RolloutVersionError:
                handle = self.submit_round(batch, seeds=handle.seeds)
                rollout = self.collect_round(handle)
            next_batch = next(batches, None)
            next_handle = (
                self.submit_round(next_batch) if next_batch is not None else None
            )
            yield rollout
            batch, handle = next_batch, next_handle

    def submit_round(
        self, batch: Dict, seeds: Optional[List[int]] = None
    ) -> PendingRound:
        if self._closed:
            raise RuntimeError("async rollout coordinator is closed")
        if self._active_round is not None:
            raise RuntimeError("only one rollout round may be in flight")
        total = len(next(iter(batch.values())))
        if total == 0:
            raise ValueError("async rollout round cannot be empty")
        group_size = self.config.params.group_size
        fresh = seeds is None
        if fresh:
            seeds = _response_seeds(
                self.config.random_seed,
                self._sample_cursor,
                total,
                group_size,
                self.config.learner_rank,
            )
        if len(seeds) != total * group_size:
            raise ValueError("rollout seeds must match the prompt/response count")
        version = self._policy_version
        n_workers = len(self._processes)
        jobs = {
            i: list(range(i, total, n_workers)) for i in range(min(total, n_workers))
        }
        try:
            self._sync_weights(version)
            self._round_id += 1
            request_ids = {
                index: self._send_command(
                    index,
                    MessageKind.GENERATE,
                    round_id=self._round_id,
                    version=version,
                    payload=GenerationRequest(
                        slice_batch(batch, indices, total),
                        slice_seeds(seeds, indices, group_size),
                    ),
                )
                for index, indices in jobs.items()
            }
            handle = PendingRound(
                total,
                jobs,
                version,
                self._round_id,
                time.monotonic(),
                request_ids,
                seeds,
            )
            self._active_round = handle
            if fresh:
                self._sample_cursor += total
            return handle
        except BaseException:
            self.close(force=True)
            raise

    def collect_round(self, handle: PendingRound) -> RolloutResult:
        if handle is not self._active_round:
            raise RuntimeError("round handle is not active")
        wait_started = time.perf_counter()
        try:
            messages = self._collect_replies(
                list(handle.jobs),
                MessageKind.RESULT,
                handle.started + self.config.generation_timeout_s,
                handle.request_ids,
                round_id=handle.round_id,
                version=handle.version,
            )
        except BaseException:
            self.close(force=True)
            raise
        finally:
            self._active_round = None
        self.learner_wait_seconds += time.perf_counter() - wait_started

        parts, durations = [], []
        for index, indices in handle.jobs.items():
            payload = messages[index].payload
            if payload.rollout.policy_version != handle.version:
                raise RolloutVersionError("mixed rollout versions")
            parts.append((indices, payload.rollout))
            durations.append(payload.generation_seconds)
            device = self.config.devices[index]
            self.peak_gpu_memory[device] = max(
                self.peak_gpu_memory.get(device, 0), payload.peak_gpu_memory
            )

        lag = self._policy_version - handle.version
        if lag < 0 or lag > self.config.max_policy_lag:
            raise RolloutVersionError(
                f"rollout policy lag {lag} exceeds {self.config.max_policy_lag}"
            )
        raw = RawRollout.merge(parts, handle.total)
        rewards = score_rollout_rewards(self.reward_model, raw).to(device="cpu")
        self.generated_tokens += int(raw.response_mask.sum().item())
        self.generation_seconds += max(durations)
        return RolloutResult.from_raw(raw, rewards)

    def close(self, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        weights_closed = False
        try:
            if not force:
                for index, process in enumerate(self._processes):
                    if process.is_alive():
                        try:
                            self._send_command(index, MessageKind.STOP)
                        except (BrokenPipeError, EOFError, OSError, RuntimeError):
                            pass
                self.weights.close()
                weights_closed = True
                deadline = time.monotonic() + 5.0
                for process in self._processes:
                    process.join(max(0.0, deadline - time.monotonic()))
        finally:
            for process in self._processes:
                if process.is_alive():
                    process.terminate()
            deadline = time.monotonic() + 5.0
            for process in self._processes:
                process.join(max(0.0, deadline - time.monotonic()))
                if process.is_alive():
                    process.kill()
                    process.join(1.0)
            for conn in self._pipes:
                conn.close()
            if not weights_closed:
                self.weights.close(force=True)
