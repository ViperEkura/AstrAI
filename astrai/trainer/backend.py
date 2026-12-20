"""Rollout backends: where online-RL generation physically runs."""

from contextlib import nullcontext
from typing import Callable, List, Optional, Protocol, Sequence, TypeVar

import torch
from torch import nn

from astrai.inference.core.loop import EngineLoop
from astrai.inference.types import EngineConfig, GenerationResult, RequestSpec

T = TypeVar("T")


def _device_context(device):
    """Pin CUDA work to ``device``; a no-op on CPU."""
    if isinstance(device, torch.device) and device.type == "cuda":
        return torch.cuda.device(device)
    if isinstance(device, str) and device.startswith("cuda"):
        return torch.cuda.device(torch.device(device))
    return nullcontext()


class RolloutBackend(Protocol):
    """Where rollout generation runs, behind the policy-version protocol."""

    @property
    def device(self): ...

    @property
    def policy_version(self) -> int: ...

    def generate(
        self, specs: Sequence[RequestSpec], *, return_logprobs: bool = False
    ) -> List[GenerationResult]: ...

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T: ...

    def with_policy_snapshot(self, inspect: Callable[[int], T]) -> T: ...


class ColocatedBackend:
    """EngineLoop wrapping the training model object itself."""

    def __init__(self, engine_loop: EngineLoop):
        self.engine_loop = engine_loop

    @property
    def device(self):
        return self.engine_loop.device

    @property
    def policy_version(self) -> int:
        return self.engine_loop.policy_version

    def generate(
        self, specs: Sequence[RequestSpec], *, return_logprobs: bool = False
    ) -> List[GenerationResult]:
        def generate_with_snapshot(_version):
            model = self.engine_loop.model
            was_training = model.training
            model.eval()
            try:
                return self.engine_loop.run(specs, return_logprobs=return_logprobs)
            finally:
                model.train(was_training)

        return self.engine_loop.with_policy_snapshot(generate_with_snapshot)

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        return self.engine_loop.apply_weight_update(policy_version, update)

    def with_policy_snapshot(self, inspect: Callable[[int], T]) -> T:
        return self.engine_loop.with_policy_snapshot(inspect)


class ReplicaBackend:
    """Frozen policy copy on its own CUDA device, used by async_round workers."""

    def __init__(
        self,
        model: nn.Module,
        device,
        max_batch_size: int = 16,
        max_seq_len: Optional[int] = None,
        policy_version: int = 0,
        enable_cuda_graph: bool = True,
    ):
        model.eval()
        with _device_context(device):
            self.engine_loop = EngineLoop(
                model=model,
                config=EngineConfig(
                    max_batch_size=max_batch_size,
                    max_seq_len=max_seq_len,
                    device=str(device) if isinstance(device, torch.device) else device,
                    enable_cuda_graph=enable_cuda_graph,
                    policy_version=policy_version,
                ),
            )
        self.model = model
        self.device = torch.device(device) if isinstance(device, str) else device

    @property
    def policy_version(self) -> int:
        return self.engine_loop.policy_version

    def generate(
        self, specs: Sequence[RequestSpec], *, return_logprobs: bool = False
    ) -> List[GenerationResult]:
        with _device_context(self.device):
            return self.engine_loop.run(specs, return_logprobs=return_logprobs)

    def apply_weight_update(
        self, policy_version: Optional[int], update: Callable[[int], T]
    ) -> T:
        return self.engine_loop.apply_weight_update(policy_version, update)

    def with_policy_snapshot(self, inspect: Callable[[int], T]) -> T:
        return self.engine_loop.with_policy_snapshot(inspect)
