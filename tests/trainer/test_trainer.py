from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

import astrai.trainer.context.builder as builder_module
from astrai.config import (
    CheckpointConfig,
    ComponentSpec,
    DataLoaderConfig,
    ParallelConfig,
    RolloutConfig,
    TrainConfig,
)
from astrai.factory import BaseFactory
from astrai.trainer import Trainer
from astrai.trainer import components as dataset_component
from astrai.trainer.components import build_scheduler_component
from astrai.trainer.context import TrainContext, TrainContextBuilder
from tests.support.checkpoint import load_checkpoint_meta
from tests.support.rollout import RandomTokenDataset
from tests.support.trainer import _extract_group


class NoCopyDataset(Dataset):
    def __init__(self, length=1):
        self.length = length

    def __deepcopy__(self, memo):
        raise AssertionError("Dataset must not be copied into checkpoint metadata")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return index


def custom_dataset_factory():
    return NoCopyDataset(length=3), None


def _config(**overrides):
    values = dict(
        model=ComponentSpec(
            type="torch.nn:Linear", params={"in_features": 1, "out_features": 1}
        ),
        strategy="seq",
        dataset=ComponentSpec(
            type="tests.trainer.test_trainer:NoCopyDataset", params={}
        ),
        optimizer=ComponentSpec(type="torch.optim:SGD", params={"lr": 0.1}),
        scheduler=ComponentSpec(
            type="torch.optim.lr_scheduler:StepLR",
            params={"step_size": 1, "gamma": 1.0},
        ),
    )
    values.update(overrides)
    parallel = values.pop("parallel", None) or _extract_group(
        values, ParallelConfig, defaults={"device_type": "cpu"}
    )
    dataloader = values.pop("dataloader", None) or _extract_group(
        values, DataLoaderConfig
    )
    checkpoint = values.pop("checkpoint", None) or _extract_group(
        values, CheckpointConfig
    )
    rollout = values.pop("rollout", None) or _extract_group(
        values, RolloutConfig, prefix="rollout_"
    )
    return TrainConfig(
        parallel=parallel,
        dataloader=dataloader,
        checkpoint=checkpoint,
        rollout=rollout,
        **values,
    )


def test_checkpoint_snapshot_does_not_copy_runtime_objects():
    class RuntimeFactory:
        def __call__(self):
            raise AssertionError("Snapshot must not invoke runtime factories")

        def __deepcopy__(self, memo):
            raise AssertionError("Snapshot must not copy runtime factories")

    snapshot = _config(
        reward_model_fn=RuntimeFactory(),
        critic_model_fn=RuntimeFactory(),
        critic_optimizer_fn=RuntimeFactory(),
    ).to_dict()
    assert snapshot["dataset"]["type"].endswith(":NoCopyDataset")
    assert snapshot["dataset"]["params"] == {}
    assert "model_fn" not in snapshot
    assert "optimizer_fn" not in snapshot
    assert "reward_model_fn" not in snapshot
    assert "critic_model_fn" not in snapshot
    assert "critic_optimizer_fn" not in snapshot


def test_component_specs_resolve_without_trainer_branches():
    config = _config(
        model=ComponentSpec(
            type="torch.nn:Linear", params={"in_features": 2, "out_features": 2}
        ),
        optimizer=ComponentSpec(type="torch.optim:SGD", params={"lr": 0.1}),
        scheduler=ComponentSpec(
            type="torch.optim.lr_scheduler:StepLR",
            params={"step_size": "$total_steps", "gamma": 0.5},
        ),
    )
    builder = TrainContextBuilder(config)
    model = builder._instantiate_model({})
    optimizer = builder._instantiate_optimizer(model)
    scheduler = builder._instantiate_scheduler(optimizer, dataset_len=9)

    assert isinstance(model, torch.nn.Linear)
    assert optimizer.param_groups[0]["params"][0] is model.weight
    assert scheduler.step_size == 2
    assert config.to_dict()["scheduler"]["params"]["step_size"] == "$total_steps"


def test_scheduler_counts_only_unpadded_global_windows():
    config = _config(
        dp_size=2,
        batch_per_device=2,
        grad_accum_steps=2,
        epoch_tail_policy="drop",
    )
    optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=0.1)
    spec = ComponentSpec(
        type="torch.optim.lr_scheduler:StepLR",
        params={"step_size": "$total_steps", "gamma": 0.5},
    )
    scheduler = build_scheduler_component(spec, optimizer, 7, config)
    assert scheduler.step_size == 0


def test_builder_creates_and_splits_context_dataset(monkeypatch):
    created = []
    original_load = dataset_component.load_dataset_component

    def track_load(kind, path, params):
        dataset = original_load(kind, path, params)
        created.append(dataset)
        return dataset

    monkeypatch.setattr(dataset_component, "load_dataset_component", track_load)
    config = _config(
        dataset=ComponentSpec(
            type="tests.trainer.test_trainer:NoCopyDataset", params={"length": 10}
        ),
        val_split=0.2,
    )
    context = TrainContext(config=config)
    TrainContextBuilder(config)._create_datasets(context)

    assert created == [context.dataset.dataset]
    assert context.dataset_len == 8
    assert len(context.val_dataset) == 2
    assert context.val_dataset.dataset is created[0]


def test_builder_resolves_custom_dataset():
    config = _config(
        dataset=ComponentSpec(
            type="tests.trainer.test_trainer:custom_dataset_factory",
        )
    )
    context = TrainContext(config=config)
    TrainContextBuilder(config)._create_datasets(context)
    assert context.dataset_len == 3
    assert context.val_dataset is None
    assert isinstance(context.dataset, NoCopyDataset)


def test_factory_preserves_arguments_and_rejects_unknown_options():
    class Component:
        def __init__(self, value):
            self.value = value

    class Factory(BaseFactory[Component]):
        pass

    Factory.register("component")(Component)
    assert Factory.create("component", value=1).value == 1
    with pytest.raises(TypeError):
        Factory.create("component", value=1, typo=2)
    config = {"value": 1, "other_component_option": 2}
    assert Factory.create_from_config("component", config).value == 1
    assert Factory.create_from_config("component", config, value=3).value == 3
    with pytest.raises(TypeError):
        Factory.create_from_config("component", config, typo=2)
    assert config == {"value": 1, "other_component_option": 2}


def test_builder_closes_rollout_after_configuration_failure(monkeypatch):
    closed = []
    rollout = SimpleNamespace(close=lambda: closed.append(True))
    context = SimpleNamespace(rollout=None, dataset=[], val_dataset=None)
    builder = TrainContextBuilder(_config())
    monkeypatch.setattr(builder_module, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        builder_module, "build_topology", lambda **_: SimpleNamespace(tp_size=1)
    )
    monkeypatch.setattr(
        builder, "_load_preloaded_state", lambda: SimpleNamespace(model_config={})
    )
    monkeypatch.setattr(builder, "_create_executor", lambda: object())
    monkeypatch.setattr(builder, "_validate_rollout_configuration", lambda _: None)
    monkeypatch.setattr(builder, "_create_context", lambda *_: context)
    monkeypatch.setattr(builder, "_prepare_model", lambda *_: None)
    monkeypatch.setattr(builder, "_restore_optimizer_state", lambda *_: None)
    monkeypatch.setattr(builder, "_create_datasets", lambda *_: None)
    monkeypatch.setattr(builder, "_create_dataloaders", lambda *_: None)
    monkeypatch.setattr(builder, "_create_strategy", lambda *_: {})

    def fail_configure(ctx, _):
        ctx.rollout = rollout
        raise RuntimeError("rollout setup failed")

    monkeypatch.setattr(builder, "_configure_rollout", fail_configure)
    with pytest.raises(RuntimeError, match="rollout setup failed"):
        builder.build()
    assert closed == [True]


@pytest.mark.parametrize(
    "batch_per_device,grad_accum_steps", [(1, 1), (2, 1), (4, 1), (2, 4)]
)
def test_training_commits_small_epoch(
    base_test_env, train_config_factory, batch_per_device, grad_accum_steps
):
    config = train_config_factory(
        dataset=RandomTokenDataset(length=8),
        test_dir=base_test_env["test_dir"],
        device=base_test_env["device"],
        batch_per_device=batch_per_device,
        grad_accum_steps=grad_accum_steps,
    )
    Trainer(config).train()
    expected_steps = 8 // (batch_per_device * grad_accum_steps)
    # The periodic step-5 checkpoint may precede the final checkpoint in os.walk.
    final_checkpoint = (
        Path(base_test_env["test_dir"]) / f"epoch_0_step_{expected_steps}"
    )
    meta = load_checkpoint_meta(final_checkpoint)
    assert meta["consumed_samples"] == 8
    assert meta["optimizer_step"] == expected_steps


@pytest.mark.parametrize("strategy", ["dpo", "grpo"])
def test_lora_offline_dpo_and_grpo_startup_and_step(
    base_test_env, train_config_factory, monkeypatch, strategy
):
    from astrai.config import LoRAConfig

    monkeypatch.setenv("LOCAL_DEVICE", base_test_env["device"])
    lora = LoRAConfig(r=2, alpha=4, target_modules=("q_proj", "v_proj"))
    strategy_kwargs = (
        {"beta": 0.1}
        if strategy == "dpo"
        else {"clip_eps": 0.2, "kl_coef": 0.01, "group_size": 2}
    )
    config = train_config_factory(
        dataset=RandomTokenDataset(length=4),
        test_dir=base_test_env["test_dir"],
        device=base_test_env["device"],
        strategy=strategy,
        strategy_kwargs=strategy_kwargs,
        lora=lora,
    )
    context = TrainContextBuilder(config).build()
    assert context.strategy.ref_model is not None
    assert any(k.endswith(".lora_A") for k in context.strategy.ref_model.state_dict())
    if strategy == "grpo":
        assert context.strategy.old_model is not None
        batch = {
            "prompts": torch.randint(1, 50, (2, 4)),
            "responses": torch.randint(1, 50, (2, 2, 4)),
            "masks": torch.ones(2, 2, 4),
            "rewards": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        }
        out = context.strategy.compute_loss_output(batch)
        out["loss"].backward()
        context.optimizer.step()
        context.strategy.after_update()
    else:
        batch = {
            "chosen": torch.randint(1, 50, (2, 6)),
            "chosen_mask": torch.ones(2, 6),
            "rejected": torch.randint(1, 50, (2, 6)),
            "rejected_mask": torch.ones(2, 6),
        }
        out = context.strategy.compute_loss_output(batch)
        out["loss"].backward()
        context.optimizer.step()


def _rollout_val_dp_worker():
    import torch.distributed as dist

    from astrai.parallel.topology import ParallelTopology
    from astrai.trainer.callbacks.metrics import MetricCallback
    from astrai.trainer.rollout.runner import RolloutEvaluator
    from astrai.trainer.rollout.types import RawRollout, SamplingParams

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    class _StubGenerator:
        def generate(self, batch, params):
            return batch["raw"]

    class _StubReward:
        def score(self, messages, ground_truths=None, **kwargs):
            return torch.tensor(messages, dtype=torch.float32)

    def _make_batch(rewards_list, lengths_list, reasons_list):
        max_len = max(lengths_list)
        mask = torch.zeros(1, len(lengths_list), max_len, dtype=torch.bool)
        for idx, length in enumerate(lengths_list):
            mask[0, idx, :length] = True
        raw = RawRollout(
            prompts=torch.zeros(1, 2, dtype=torch.long),
            prompt_mask=torch.ones(1, 2, dtype=torch.bool),
            responses=torch.zeros(1, len(lengths_list), max_len, dtype=torch.long),
            response_mask=mask,
            logprobs_old=torch.zeros(1, len(lengths_list), max_len),
            messages=[rewards_list],
            finish_reasons=[reasons_list],
        )
        return {"raw": raw}

    if rank == 0:
        batches = [
            _make_batch([1.0, 5.0], [4, 6], ["stop", "length"]),
            _make_batch([3.0], [8], ["stop"]),
        ]
    else:
        batches = [
            _make_batch([2.0, 9.0, 4.0], [2, 10, 6], ["length", "length", "stop"]),
        ]

    evaluator = RolloutEvaluator(_StubGenerator(), _StubReward(), SamplingParams())
    topology = ParallelTopology(world_size=world_size, device_type="cpu")
    ctx = TrainContext(
        world_size=world_size,
        rank=rank,
        topology=topology,
        config=_config(),
        val_dataloader=batches,
        val_evaluator=evaluator,
    )
    cb = MetricCallback(metrics=[])
    got = cb._run_rollout_validation(ctx)

    all_rewards = torch.tensor([1.0, 5.0, 3.0, 2.0, 9.0, 4.0], dtype=torch.float64)
    all_lengths = torch.tensor([4.0, 6.0, 8.0, 2.0, 10.0, 6.0], dtype=torch.float64)
    assert got["num_responses"] == pytest.approx(6.0)
    assert got["reward_max"] == pytest.approx(9.0)
    assert got["reward_mean"] == pytest.approx(all_rewards.mean().item())
    assert got["reward_std"] == pytest.approx(
        all_rewards.std(unbiased=False).item(), rel=1e-6
    )
    assert got["response_len_mean"] == pytest.approx(all_lengths.mean().item())
    assert got["truncation_rate"] == pytest.approx(0.5)

    # Also verify fallback path when a custom evaluator only implements evaluate().
    class _LegacyEvaluator:
        def evaluate(self, batch):
            return evaluator.evaluate(batch)

    ctx.val_evaluator = _LegacyEvaluator()
    legacy = cb._run_rollout_validation(ctx)
    for key in got:
        assert legacy[key] == pytest.approx(got[key], rel=1e-5, abs=1e-6)


@pytest.mark.distributed
def test_rollout_validation_multi_batch_and_dp_reduction():
    from astrai.parallel.setup import spawn_parallel_fn

    spawn_parallel_fn(
        _rollout_val_dp_worker,
        world_size=2,
        backend="gloo",
        device_type="cpu",
        process_group_timeout=30.0,
    )


def test_sgdr_scheduler_warmup_ratio_one_terminates():
    from astrai.trainer.components import build_scheduler_component

    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=0.1)
    cfg = _config(
        scheduler=ComponentSpec(type="sgdr", params={"warmup_ratio": 1.0}),
        batch_per_device=2,
        grad_accum_steps=1,
        n_epoch=1,
    )
    scheduler = build_scheduler_component(cfg.scheduler, opt, dataset_len=4, cfg=cfg)
    assert scheduler.cycle_length >= 1
    for _ in range(5):
        opt.step()
        scheduler.step()
        lrs = scheduler.get_last_lr()
        assert len(lrs) == 1 and lrs[0] >= 0.0
