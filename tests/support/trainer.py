import json
import os
from dataclasses import fields as dc_fields

import torch

from astrai.config import (
    ActivationCheckpointingConfig,
    CheckpointConfig,
    ComponentSpec,
    CPConfig,
    DataLoaderConfig,
    DPConfig,
    LauncherConfig,
    ParallelConfig,
    PPConfig,
    RolloutConfig,
    TPConfig,
    TrainConfig,
)
from astrai.model.value import ValueModel
from astrai.trainer.callbacks import CheckpointCallback
from astrai.trainer.context import TrainContext
from tests.support.models import TINY_CONFIG


def make_online_value_model(model_config):
    return ValueModel(model_config).to(dtype=torch.float32)


def _extract_group(kwargs, cls, prefix: str = "", defaults=None):
    out = dict(defaults or {})
    for f in dc_fields(cls):
        for key in (f"{prefix}{f.name}", f.name):
            if key in kwargs:
                out[f.name] = kwargs.pop(key)
                break
    return cls(**out)


def extract_parallel_groups(
    kwargs, *, default_device: str = "cpu", default_dp_mode: str = "none"
):
    """Pop flat test kwargs into (LauncherConfig, ParallelConfig, ActivationCheckpointingConfig)."""
    launcher = kwargs.pop("launcher", None)
    if launcher is None:
        launcher = _extract_group(
            kwargs, LauncherConfig, defaults={"device_type": default_device}
        )
    parallel = kwargs.pop("parallel", None)
    if parallel is None:
        parallel = ParallelConfig(
            dp=_extract_group(
                kwargs, DPConfig, prefix="dp_", defaults={"mode": default_dp_mode}
            ),
            pp=_extract_group(kwargs, PPConfig, prefix="pp_"),
            cp=_extract_group(kwargs, CPConfig, prefix="cp_"),
            tp=_extract_group(kwargs, TPConfig, prefix="tp_"),
        )
    act_ckpt = kwargs.pop("activation_checkpointing", None)
    if act_ckpt is None:
        modules = kwargs.pop("gradient_checkpointing_modules", [])
        pp_counts = list(kwargs.pop("pp_checkpoint_counts", []))
        if modules:
            act_ckpt = ActivationCheckpointingConfig(
                mode="selective",
                targets=[f"{m.__module__}:{m.__qualname__}" for m in modules],
                per_stage_layers=pp_counts,
            )
        elif pp_counts:
            act_ckpt = ActivationCheckpointingConfig(
                mode="full", per_stage_layers=pp_counts
            )
        else:
            act_ckpt = ActivationCheckpointingConfig()
    return launcher, parallel, act_ckpt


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
):
    """Factory function to create common TrainConfig for tests."""
    launcher, parallel, act_ckpt = extract_parallel_groups(
        kwargs, default_device=device
    )
    dataloader = kwargs.pop("dataloader", None)
    if dataloader is None:
        dataloader = _extract_group(kwargs, DataLoaderConfig)
    checkpoint = kwargs.pop("checkpoint", None)
    if checkpoint is None:
        checkpoint = _extract_group(
            kwargs,
            CheckpointConfig,
            defaults={"ckpt_dir": test_dir, "ckpt_interval": ckpt_interval},
        )
    rollout = kwargs.pop("rollout", None)
    if rollout is None:
        rollout = _extract_group(kwargs, RolloutConfig, prefix="rollout_")

    return TrainConfig(
        strategy=strategy,
        model=ComponentSpec(type="autoregressive_lm", params={"config": TINY_CONFIG}),
        dataset=ComponentSpec(
            type=f"{type(dataset).__module__}:{type(dataset).__qualname__}",
            params={
                **{
                    key: getattr(dataset, key)
                    for key in (
                        "length",
                        "max_length",
                        "vocab_size",
                        "with_loss_mask",
                        "stop_after",
                    )
                    if hasattr(dataset, key)
                }
            },
        ),
        optimizer=ComponentSpec(type="torch.optim:AdamW", params={"lr": 0.001}),
        scheduler=ComponentSpec(
            type="cosine",
            params={"warmup_steps": 10, "lr_decay_steps": 10, "min_rate": 0.05},
        ),
        launcher=launcher,
        parallel=parallel,
        activation_checkpointing=act_ckpt,
        dataloader=dataloader,
        checkpoint=checkpoint,
        rollout=rollout,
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
