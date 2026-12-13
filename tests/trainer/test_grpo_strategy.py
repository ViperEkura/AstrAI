import pytest
import torch

from astrai.model.autoregressive_lm import AutoRegressiveLM
from astrai.trainer.strategy import GRPOStrategy
from tests.support.models import make_frozen, make_model
from tests.support.rollout import FakeExecutor


def _make_batch(
    batch_size=2, group_size=4, prompt_len=8, response_len=12, device="cpu"
):
    """Construct a GRPO batch with deterministic shapes.

    Returns dict with prompts [B, P], responses [B, G, R], masks [B, G, R],
    rewards [B, G].
    """
    prompts = torch.randint(0, 200, (batch_size, prompt_len), device=device)
    responses = torch.randint(
        0, 200, (batch_size, group_size, response_len), device=device
    )
    masks = torch.ones(batch_size, group_size, response_len, device=device)
    rewards = torch.randn(batch_size, group_size, device=device)
    return {
        "prompts": prompts,
        "responses": responses,
        "masks": masks,
        "rewards": rewards,
    }


@pytest.fixture
def grpo_strategy(cpu_device):
    """Build a GRPOStrategy with a small real model and fake executor."""
    model, config = make_model(cpu_device)
    old_model = make_frozen(model, cpu_device)
    ref_model = make_frozen(model, cpu_device)

    strategy = GRPOStrategy(
        model=model,
        device=cpu_device,
        old_model=old_model,
        ref_model=ref_model,
        clip_eps=0.2,
        kl_coef=0.01,
        group_size=4,
        model_fn=lambda c=config: AutoRegressiveLM(c).to(device=cpu_device),
        executor=FakeExecutor(),
    )
    return strategy, cpu_device


def test_grpo_loss_backward(grpo_strategy):
    """Loss is differentiable w.r.t. policy model parameters."""
    strategy, device = grpo_strategy
    batch = _make_batch(device=device)
    loss = strategy.compute_loss(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(
        parameter.grad is None
        for frozen in (strategy.ref_model, strategy.old_model)
        for parameter in frozen.parameters()
    )
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in strategy.model.parameters()
    )
    assert has_grad


def test_grpo_reuses_supplied_behavior_logprobs(grpo_strategy):
    """A rollout batch must not forward the old policy again."""
    strategy, device = grpo_strategy

    class _FailingOldPolicy(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("old policy forward should not run")

    strategy.old_model = _FailingOldPolicy()
    batch = _make_batch(device=device)
    batch["logprobs_old"] = torch.zeros_like(batch["responses"], dtype=torch.float)

    loss = strategy.compute_loss(batch)
    assert torch.isfinite(loss).item()


def test_grpo_requires_behavior_source(grpo_strategy):
    strategy, device = grpo_strategy
    strategy.old_model = None
    with pytest.raises(ValueError, match="must provide logprobs_old"):
        strategy.compute_loss(_make_batch(device=device))


@pytest.mark.parametrize("invalid", ["shape", "nonfinite"])
def test_grpo_rejects_invalid_behavior_logprobs(grpo_strategy, invalid):
    strategy, device = grpo_strategy
    batch = _make_batch(device=device)
    if invalid == "shape":
        batch["logprobs_old"] = torch.zeros(1, device=device)
        match = "shape must match responses"
    else:
        batch["logprobs_old"] = torch.zeros_like(batch["responses"], dtype=torch.float)
        batch["logprobs_old"][0, 0, 0] = float("nan")
        match = "only finite values"
    with pytest.raises(ValueError, match=match):
        strategy.compute_loss(batch)


def test_grpo_dapo_clip_higher_changes_positive_advantage_bound(
    grpo_strategy, monkeypatch
):
    strategy, device = grpo_strategy
    batch = {
        "prompts": torch.tensor([[5]], device=device),
        "responses": torch.tensor([[[6], [7]]], device=device),
        "masks": torch.ones(1, 2, 1, device=device),
        "rewards": torch.tensor([[1.0, -1.0]], device=device),
    }
    policy_logprobs = torch.log(
        torch.tensor([[1.25], [0.75]], device=device, dtype=torch.float32)
    )
    zeros = torch.zeros_like(policy_logprobs)

    def policy_loss(clip_eps_high):
        strategy.clip_eps_high = clip_eps_high
        outputs = iter(
            [
                policy_logprobs,
                zeros,
                policy_logprobs,
            ]
        )

        def fake_rollout_logprobs(*_args, **_kwargs):
            return {
                "logprobs": next(outputs).view(1, 2, 1),
                "aux_loss": None,
                "router_stats": None,
            }

        monkeypatch.setattr(
            "astrai.trainer.strategy.grpo.rollout_token_logprobs",
            fake_rollout_logprobs,
        )
        metrics = strategy.compute_loss_output(batch)["metrics"]
        return metrics["policy_loss"], metrics

    loss_two, metrics_two = policy_loss(0.2)
    assert loss_two == pytest.approx(-0.2, abs=1e-6)
    loss_high, _ = policy_loss(0.28)
    assert loss_high == pytest.approx(-0.225, abs=1e-6)

    # Importance-ratio drift observability: the fake policy logprobs make
    # ratio = exp(log(1.25)) and exp(log(0.75)) on the single valid token.
    assert metrics_two["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert metrics_two["ratio_min"] == pytest.approx(0.75, abs=1e-6)
    assert metrics_two["ratio_max"] == pytest.approx(1.25, abs=1e-6)
    assert metrics_two["clip_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"clip_eps_low": 1.0}, "clip_eps_low"),
        ({"clip_eps_high": float("nan")}, "clip_eps_high"),
        (
            {"clip_eps_low": 0.3, "clip_eps_high": 0.2},
            "greater than or equal",
        ),
    ],
)
def test_grpo_rejects_invalid_asymmetric_clip(grpo_strategy, kwargs, match):
    strategy, device = grpo_strategy
    with pytest.raises(ValueError, match=match):
        GRPOStrategy(
            model=strategy.model,
            device=device,
            old_model=strategy.old_model,
            ref_model=strategy.ref_model,
            clip_eps=0.2,
            executor=FakeExecutor(),
            **kwargs,
        )


def test_grpo_token_and_sequence_aggregation_weight_lengths_differently(
    grpo_strategy,
):
    strategy, device = grpo_strategy
    losses = torch.tensor([[[1.0, 1.0, 0.0, 0.0], [3.0, 3.0, 3.0, 3.0]]], device=device)
    masks = torch.tensor([[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]], device=device)

    strategy.loss_aggregation = "token"
    token_loss = strategy._reduce_token_loss(losses, masks)
    strategy.loss_aggregation = "sequence"
    sequence_loss = strategy._reduce_token_loss(losses, masks)

    assert token_loss.item() == pytest.approx(14.0 / 6.0)
    assert sequence_loss.item() == pytest.approx(2.0)


def test_grpo_dapo_soft_overlong_reward_shaping(grpo_strategy):
    strategy, device = grpo_strategy
    strategy.overlong_max_len = 8
    strategy.overlong_buffer_len = 2
    strategy.overlong_penalty_scale = 0.5
    rewards = torch.zeros(1, 4, device=device)
    masks = torch.zeros(1, 4, 8, device=device)
    for index, length in enumerate((5, 6, 7, 8)):
        masks[0, index, :length] = 1

    shaped, penalty = strategy._shape_overlong_rewards(rewards, masks)

    assert penalty is not None
    torch.testing.assert_close(
        penalty, torch.tensor([[0.0, 0.0, -0.5, -1.0]], device=device)
    )
    torch.testing.assert_close(
        shaped, torch.tensor([[0.0, 0.0, -0.25, -0.5]], device=device)
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"loss_aggregation": "batch"}, "loss_aggregation"),
        ({"overlong_buffer_len": 4}, "requires overlong_max_len"),
        (
            {"overlong_max_len": 8, "overlong_buffer_len": 9},
            "no greater than overlong_max_len",
        ),
        (
            {
                "overlong_max_len": 8,
                "overlong_buffer_len": 2,
                "overlong_penalty_scale": -0.1,
            },
            "overlong_penalty_scale",
        ),
    ],
)
def test_grpo_rejects_invalid_dapo_objective_options(grpo_strategy, kwargs, match):
    strategy, device = grpo_strategy
    with pytest.raises((TypeError, ValueError), match=match):
        GRPOStrategy(
            model=strategy.model,
            device=device,
            old_model=strategy.old_model,
            ref_model=strategy.ref_model,
            executor=FakeExecutor(),
            **kwargs,
        )


def test_grpo_prompt_tokens_masked(grpo_strategy):
    """When only prompt-equivalent tokens are unmasked (response mask all 0),
    the policy loss should be zero (no valid tokens contribute)."""
    strategy, device = grpo_strategy
    batch = _make_batch(device=device)
    batch["masks"] = torch.zeros_like(batch["masks"])
    loss = strategy.compute_loss(batch)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_grpo_identical_rewards_zero_advantage(grpo_strategy):
    """When all group rewards are identical, advantage is 0 -> policy_loss is 0.
    Only the KL term remains (which is 0 when policy == ref at init)."""
    strategy, device = grpo_strategy
    batch = _make_batch(device=device)
    batch["rewards"] = torch.ones(batch["rewards"].shape, device=device)
    loss = strategy.compute_loss(batch)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("with_old_model", [False, True], ids=["online", "offline"])
def test_after_update_refreshes_the_old_policy(grpo_strategy, with_old_model):
    strategy, _ = grpo_strategy
    if not with_old_model:
        strategy.old_model = None
    with torch.no_grad():
        for parameter in strategy.model.parameters():
            parameter.add_(0.05)
    strategy.after_update()
    if with_old_model:
        for actual, expected in zip(
            strategy.old_model.parameters(), strategy.model.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_grpo_dr_grpo_fixed_norm_and_no_std_division(grpo_strategy):
    strategy, device = grpo_strategy
    dr = GRPOStrategy(
        model=strategy.model,
        device=device,
        old_model=strategy.old_model,
        ref_model=strategy.ref_model,
        kl_coef=0.0,
        loss_aggregation="dr_grpo",
        loss_norm_tokens=16,
        norm_adv_by_std=False,
        executor=FakeExecutor(),
    )
    batch = _make_batch(
        batch_size=2, group_size=4, prompt_len=4, response_len=6, device=device
    )
    # Prompt 0 has zero variance; prompt 1 has spread rewards
    batch["rewards"] = torch.tensor(
        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]], device=device
    )
    out = dr.compute_loss_output(batch)
    assert torch.isfinite(out["loss"])
    assert out["metrics"]["zero_var_group_ratio"] == pytest.approx(0.5)
    # Microbatching with dr_grpo weights by valid sequence count -> exact match
    micro = list(dr.loss_outputs(batch, microbatch_prompts=1))
    assert len(micro) == 2
    torch.testing.assert_close(
        micro[0]["loss"] + micro[1]["loss"], out["loss"], atol=1e-5, rtol=1e-5
    )


def test_grpo_gspo_and_cispo_objectives(grpo_strategy):
    strategy, device = grpo_strategy
    batch = _make_batch(
        batch_size=1, group_size=2, prompt_len=4, response_len=4, device=device
    )
    batch["rewards"] = torch.tensor([[0.0, 1.0]], device=device)
    # Perturb old_model so ratio != 1 and triggers clipping
    with torch.no_grad():
        for p in strategy.old_model.parameters():
            p.add_(1.5)

    for loss_type in ("gspo", "cispo"):
        s = GRPOStrategy(
            model=strategy.model,
            device=device,
            old_model=strategy.old_model,
            ref_model=strategy.ref_model,
            kl_coef=0.0,
            clip_eps=0.1,
            policy_loss_type=loss_type,
            executor=FakeExecutor(),
        )
        strategy.model.zero_grad(set_to_none=True)
        out = s.compute_loss_output(batch)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        grad_norm = sum(
            p.grad.abs().sum().item()
            for p in strategy.model.parameters()
            if p.grad is not None
        )
        assert grad_norm > 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"loss_aggregation": "dr_grpo"}, "loss_norm_tokens"),
        ({"loss_aggregation": "dr_grpo", "loss_norm_tokens": 0}, "loss_norm_tokens"),
        ({"policy_loss_type": "unknown"}, "policy_loss_type"),
        ({"norm_adv_by_std": "yes"}, "norm_adv_by_std"),
    ],
)
def test_grpo_rejects_invalid_stability_options(grpo_strategy, kwargs, match):
    strategy, device = grpo_strategy
    with pytest.raises((TypeError, ValueError), match=match):
        GRPOStrategy(
            model=strategy.model,
            device=device,
            old_model=strategy.old_model,
            ref_model=strategy.ref_model,
            executor=FakeExecutor(),
            **kwargs,
        )


def _async_grpo_ddp_asymmetric_worker():
    import torch.distributed as dist

    from astrai.config import (
        ComponentSpec,
        ParallelConfig,
        RolloutConfig,
        TrainConfig,
    )
    from astrai.parallel.executor import DDPExecutor
    from astrai.parallel.topology import ParallelTopology
    from astrai.trainer.context import TrainContext
    from astrai.trainer.rollout import RolloutResult
    from astrai.trainer.trainer import Trainer

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.manual_seed(17)
    raw_model, _ = make_model("cpu")
    ref_model = make_frozen(raw_model, "cpu")
    executor = DDPExecutor(grad_accum_dtype="model")
    model = executor._prepare_model(raw_model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    strategy = GRPOStrategy(
        model=model,
        device="cpu",
        old_model=None,
        ref_model=ref_model,
        clip_eps=0.2,
        kl_coef=0.01,
        group_size=2,
        executor=executor,
    )

    from tests.support.rollout import LengthRewardModel

    cfg = TrainConfig(
        strategy="online_grpo",
        model=ComponentSpec(type="autoregressive_lm"),
        dataset=ComponentSpec(type="tests.support.rollout:RandomTokenDataset"),
        optimizer=ComponentSpec(type="torch.optim:AdamW", params={"lr": 1e-2}),
        scheduler=ComponentSpec(type="constant"),
        parallel=ParallelConfig(device_type="cuda", dp_mode="ddp", dp_size=world_size),
        rollout=RolloutConfig(
            mode="async_round",
            devices=("cuda:2", "cuda:3"),
            async_train_microbatch_prompts=1,
            max_tokens=4,
            temperature=1.0,
        ),
        reward_model_fn=LengthRewardModel,
        batch_per_device=2,
    )

    class _StubRollout:
        policy_version = 0

        def apply_weight_update(self, _model, update):
            update(self.policy_version + 1)
            self.policy_version += 1

    context = TrainContext(
        world_size=world_size,
        rank=rank,
        topology=ParallelTopology(world_size=world_size, device_type="cpu"),
        config=cfg,
        model=model,
        optimizer=optimizer,
        executor=executor,
        strategy=strategy,
        rollout=_StubRollout(),
    )

    torch.manual_seed(100 + rank)
    prompts = torch.randint(1, 50, (2, 4))
    prompt_mask = torch.ones(2, 4, dtype=torch.bool)
    responses = torch.randint(1, 50, (2, 2, 4))
    response_mask = torch.ones(2, 2, 4, dtype=torch.bool)
    if rank == 1:
        # Rank 1's first prompt microbatch has zero valid response tokens -> skipped.
        response_mask[0].zero_()
    rewards = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    logprobs = torch.full((2, 2, 4), -1.0)
    batch = RolloutResult(
        prompts=prompts,
        prompt_mask=prompt_mask,
        responses=responses,
        response_mask=response_mask,
        rewards=rewards,
        logprobs_old=logprobs,
        finish_reasons=[["stop", "stop"], ["stop", "stop"]],
    )

    trainer = Trainer(cfg)
    trainer.callbacks = []
    trainer._train_batch(context, batch)
    assert context.optimizer_step == 1

    # Verify DDP stayed synchronized: rank 0 and rank 1 parameters match identically.
    for param in model.module.parameters():
        peer = param.detach().clone()
        dist.broadcast(peer, src=0)
        torch.testing.assert_close(param.detach(), peer, atol=1e-6, rtol=1e-6)


@pytest.mark.distributed
def test_grpo_async_round_ddp_asymmetric_empty_microbatches_no_deadlock():
    from astrai.parallel.setup import spawn_parallel_fn

    spawn_parallel_fn(
        _async_grpo_ddp_asymmetric_worker,
        world_size=2,
        backend="gloo",
        device_type="cpu",
        process_group_timeout=30.0,
    )
