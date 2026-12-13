"""Learning-rate schedulers with warmup and checkpoint state validation."""

import math
from abc import ABC, abstractmethod
from typing import List, Tuple

from torch.optim.lr_scheduler import LRScheduler

from astrai.factory import BaseFactory


class BaseScheduler(LRScheduler, ABC):
    """Base scheduler with linear warmup and strict state-dict validation."""

    _required_state_keys: Tuple[str, ...] = ()
    warmup_steps: int = 0
    min_rate: float = 0.01

    def _warmup_factor(self) -> float:
        return max(self.min_rate, self.last_epoch / max(self.warmup_steps, 1))

    def load_state_dict(self, state_dict):
        """Validate schedule settings before restoring PyTorch's complete state."""
        for key in self._required_state_keys:
            if key not in state_dict:
                raise KeyError(key)
        super().load_state_dict(state_dict)

    @abstractmethod
    def get_lr(self) -> List[float]:
        """Calculate the current learning rate."""
        raise NotImplementedError


class SchedulerFactory(BaseFactory[BaseScheduler]):
    """Factory for registered training schedulers."""


@SchedulerFactory.register("cosine")
class CosineScheduler(BaseScheduler):
    """Cosine decay scheduler with linear warmup and smooth decay to min_rate."""

    _required_state_keys = ("warmup_steps", "lr_decay_steps", "min_rate", "total_steps")

    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        lr_decay_steps: int,
        min_rate: float = 0.01,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.lr_decay_steps = lr_decay_steps
        self.min_rate = min_rate
        self.total_steps = warmup_steps + lr_decay_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_steps:
            factor = self._warmup_factor()
            return [base_lr * factor for base_lr in self.base_lrs]

        decay_progress = min(
            (self.last_epoch - self.warmup_steps) / max(self.lr_decay_steps, 1),
            1.0,
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        decay_factor = self.min_rate + (1.0 - self.min_rate) * cosine_decay
        return [base_lr * decay_factor for base_lr in self.base_lrs]


@SchedulerFactory.register("sgdr")
class SGDRScheduler(BaseScheduler):
    """SGDR (Stochastic Gradient Descent with Warm Restarts) scheduler."""

    _required_state_keys = ("warmup_steps", "cycle_length", "min_rate", "t_mult")

    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        cycle_length: int,
        min_rate: float = 0.01,
        t_mult: int = 2,
        last_epoch: int = -1,
    ):
        if cycle_length < 1:
            raise ValueError(f"cycle_length must be >= 1, got {cycle_length}")
        if t_mult < 1:
            raise ValueError(f"t_mult must be >= 1, got {t_mult}")
        self.warmup_steps = warmup_steps
        self.cycle_length = cycle_length
        self.min_rate = min_rate
        self.t_mult = t_mult
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_steps:
            factor = self._warmup_factor()
            return [base_lr * factor for base_lr in self.base_lrs]

        steps_since_warmup = self.last_epoch - self.warmup_steps
        current_cycle_length = self.cycle_length
        total_cycles_length = 0

        while total_cycles_length + current_cycle_length <= steps_since_warmup:
            total_cycles_length += current_cycle_length
            current_cycle_length *= self.t_mult

        steps_in_cycle = steps_since_warmup - total_cycles_length
        cosine_factor = 0.5 * (
            1.0 + math.cos(math.pi * steps_in_cycle / current_cycle_length)
        )
        factor = self.min_rate + (1.0 - self.min_rate) * cosine_factor
        return [base_lr * factor for base_lr in self.base_lrs]


@SchedulerFactory.register("wsd")
class WSDScheduler(BaseScheduler):
    """WSD (Warmup-Stable-Decay) scheduler with quadratic cooldown."""

    _required_state_keys = (
        "warmup_steps",
        "stable_steps",
        "decay_steps",
        "min_rate",
        "total_steps",
    )

    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        stable_steps: int,
        decay_steps: int,
        min_rate: float = 0.01,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.stable_steps = stable_steps
        self.decay_steps = decay_steps
        self.min_rate = min_rate
        self.total_steps = warmup_steps + stable_steps + decay_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_steps:
            factor = self._warmup_factor()
            return [base_lr * factor for base_lr in self.base_lrs]

        offset = self.last_epoch - self.warmup_steps
        if offset < self.stable_steps:
            return list(self.base_lrs)

        decay_ratio = min(
            (offset - self.stable_steps) / max(self.decay_steps, 1),
            1.0,
        )
        factor = (1.0 - self.min_rate) * (1.0 - decay_ratio) ** 2 + self.min_rate
        return [base_lr * factor for base_lr in self.base_lrs]


__all__ = [
    "BaseScheduler",
    "CosineScheduler",
    "SGDRScheduler",
    "SchedulerFactory",
    "WSDScheduler",
]
