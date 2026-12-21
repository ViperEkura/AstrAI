import json
import os

import torch

from astrai.config import (
    CheckpointConfig,
    ComponentSpec,
    LauncherConfig,
    ParallelConfig,
    TrainConfig,
)
from astrai.model.architectures.value import ValueModel
from astrai.trainer.callbacks import CheckpointCallback
from astrai.trainer.context import TrainContext
from tests.support.models import TINY_CONFIG


def make_online_value_model(model_config):
    return ValueModel(model_config).to(dtype=torch.float32)


def create_train_config(
    dataset,
    test_dir: str,
    device: str,
    strategy: str = "seq",
    n_epoch: int = 1,
    batch_per_device: int = 2,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    ckpt_interval: int = 5,
    random_seed: int = 42,
    **kwargs,
) -> TrainConfig:
    """Factory function to create common TrainConfig for tests (explicit nested configs)."""
    kwargs.setdefault("launcher", LauncherConfig(device_type=device))
    kwargs.setdefault("parallel", ParallelConfig())
    kwargs.setdefault(
        "checkpoint", CheckpointConfig(ckpt_dir=test_dir, ckpt_interval=ckpt_interval)
    )
    return TrainConfig(
        strategy=strategy,
        model=ComponentSpec(type="autoregressive_lm", params={"config": TINY_CONFIG}),
        dataset=ComponentSpec(
            type=f"{type(dataset).__module__}:{type(dataset).__qualname__}",
            params={
                key: getattr(dataset, key)
                for key in (
                    "length",
                    "max_length",
                    "vocab_size",
                    "with_loss_mask",
                    "stop_after",
                )
                if hasattr(dataset, key)
            },
        ),
        optimizer=ComponentSpec(type="torch.optim:AdamW", params={"lr": 0.001}),
        scheduler=ComponentSpec(
            type="cosine",
            params={"warmup_steps": 10, "lr_decay_steps": 10, "min_rate": 0.05},
        ),
        n_epoch=n_epoch,
        batch_per_device=batch_per_device,
        grad_accum_steps=grad_accum_steps,
        max_grad_norm=max_grad_norm,
        random_seed=random_seed,
        **kwargs,
    )


def make_resume_metadata(config, dataset_len, offset=0, step=0):
    """Build the same resume contract the checkpoint callback publishes."""
    context = TrainContext(
        config=config,
        dataset=range(dataset_len),
        world_size=config.parallel.nprocs,
        epoch_sample_offset=offset,
        optimizer_steps_completed=step,
    )
    return CheckpointCallback._meta(context)


def load_checkpoint_meta(ckpt_dir):
    """Load the first checkpoint metadata found under the given directory."""
    for root, _dirs, files in os.walk(ckpt_dir):
        if "meta.json" in files:
            with open(os.path.join(root, "meta.json")) as file:
                return json.load(file)
    raise AssertionError(f"No checkpoint meta.json found in {ckpt_dir}")
