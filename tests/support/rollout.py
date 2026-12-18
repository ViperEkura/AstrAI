import pytest
import torch
from torch.utils.data import Dataset

from astrai.trainer.rollout import BaseRewardModel, RolloutResult


def make_rollout_result(B=2, G=4, P=6, R=8, device="cpu"):
    return RolloutResult(
        prompts=torch.randint(3, 200, (B, P), device=device),
        prompt_mask=torch.ones(B, P, dtype=torch.bool, device=device),
        responses=torch.randint(3, 200, (B, G, R), device=device),
        response_mask=torch.ones(B, G, R, dtype=torch.bool, device=device),
        rewards=torch.randn(B, G, device=device),
        logprobs_old=torch.zeros(B, G, R, device=device),
    )


def instruction_collate_fn(batch):
    return {
        "instruction": [item["instruction"] for item in batch],
        "input": [item.get("input", "") for item in batch],
    }


class RandomTokenDataset(Dataset):
    """Random token dataset combining all test dataset variants.

    Parameters
    ----------
    length : int or None
        Fixed length, or ``None`` for a random length in [100, 200).
    max_length : int
        Sequence length per sample.
    vocab_size : int
        Upper bound for random token ids.
    with_loss_mask : bool
        Include a ``loss_mask`` key in each sample.
    stop_after : int or None
        Raise ``RuntimeError`` after this many samples (for early-stopping tests).
    """

    def __init__(
        self,
        length=100,
        max_length=64,
        vocab_size=1000,
        *,
        with_loss_mask=False,
        stop_after=None,
    ):
        self.length = (
            length if length is not None else int(torch.randint(100, 200, (1,)).item())
        )
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.with_loss_mask = with_loss_mask
        self.stop_after = stop_after
        self._count = 0

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.stop_after is not None:
            self._count += 1
            if self._count == self.stop_after:
                raise RuntimeError("Simulated early stopping")

        item = {
            "input_ids": torch.randint(0, self.vocab_size, (self.max_length,)),
            "target_ids": torch.randint(0, self.vocab_size, (self.max_length,)),
        }
        if self.with_loss_mask:
            item["loss_mask"] = torch.randint(0, 2, (self.max_length,))
        return item


class FakeExecutor:
    """Executor stub tracking ``sync_gradients`` and providing ``model_state_dict``."""

    use_distributed = False

    def __init__(self, sync_gradients=True):
        self._sync_gradients = sync_gradients

    @property
    def sync_gradients(self):
        return self._sync_gradients

    def model_state_dict(self, model):
        return model.state_dict()


class InstructionDataset(Dataset):
    """Small deterministic prompts shared by online training and resume tests."""

    _SAMPLES = (
        {"instruction": "Hello", "input": ""},
        {"instruction": "Tell me a story", "input": "about dragons"},
        {"instruction": "Summarize", "input": "the article"},
        {"instruction": "Translate", "input": "to French: hi"},
    )

    def __init__(self, length=4):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return dict(self._SAMPLES[index % len(self._SAMPLES)])


class LengthRewardModel(BaseRewardModel):
    def score(self, messages, ground_truths=None, **kwargs):
        return torch.tensor(
            [
                [float(len(traj[-1].get("content", ""))) for traj in group]
                for group in messages
            ]
        ).reshape(len(messages), len(messages[0]) if messages else 0)


class ConstantRewardModel(BaseRewardModel):
    def __init__(self, value: float = 1.0):
        self.value = value

    def score(self, messages, ground_truths=None, **kwargs):
        B = len(messages)
        G = len(messages[0]) if B else 0
        return torch.full((B, G), float(self.value))


def assert_rejects_invalid_behavior_logprobs(
    strategy, batch, device, invalid: str, index=(0, 0, 0)
) -> None:
    """Assert that malformed shape or non-finite ``logprobs_old`` raises ValueError."""
    if invalid == "shape":
        batch["logprobs_old"] = torch.zeros(1, device=device)
        match = "shape must match responses"
    else:
        batch["logprobs_old"] = torch.zeros_like(batch["responses"], dtype=torch.float)
        batch["logprobs_old"][index] = float("nan")
        match = "only finite values"
    with pytest.raises(ValueError, match=match):
        strategy.compute_loss(batch)


def make_rollout_batch(
    batch_size: int = 2,
    group_size: int = 4,
    prompt_len: int = 8,
    response_len: int = 12,
    device: str = "cpu",
    *,
    with_old_logprobs: bool = False,
):
    """Construct a synthetic RL rollout batch with prompts, responses, masks, and rewards."""
    batch = {
        "prompts": torch.randint(0, 200, (batch_size, prompt_len), device=device),
        "responses": torch.randint(
            0, 200, (batch_size, group_size, response_len), device=device
        ),
        "masks": torch.ones(batch_size, group_size, response_len, device=device),
        "rewards": torch.randn(batch_size, group_size, device=device),
    }
    if with_old_logprobs:
        batch["logprobs_old"] = torch.zeros(
            batch_size, group_size, response_len, device=device
        )
    return batch
